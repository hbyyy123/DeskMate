#include <Arduino.h>
#include <Romi32U4Motors.h>
#include <Romi32U4Encoders.h>
#include <Romi32U4Buttons.h>
#include <Wire.h>
#include <avr/interrupt.h>
#include <util/atomic.h>

static_assert(F_CPU == 16000000UL, "Servo timer requires the 16 MHz Romi 32U4");

constexpr bool armEndIsRearOfChassis = true;  // DeskMate drives toward its rear-mounted gripper.
constexpr uint8_t servoPins[] = {A0, A3, A4};   // Pitch, lift, gripper control.
constexpr uint16_t minimumPulse[] = {1200, 1000, 550};
constexpr uint16_t maximumPulse[] = {2350, 1900, 2350};
constexpr uint8_t address = 0x14;
constexpr uint8_t signature = 0xD8;
constexpr uint8_t startVelocity = 3, setVelocity = 4;
constexpr int16_t maxVelocityPower = 240;
constexpr uint16_t velocityLeaseMs = 150;
constexpr uint8_t waiting = 0, active = 1, done = 2, failed = 3;
constexpr uint16_t frameTicks = 40000;  // Timer3, prescale 8, 0.5 us/tick.

Romi32U4Motors motors;
Romi32U4Encoders encoders;
Romi32U4ButtonA buttonA;
volatile uint16_t pulses[3] = {};
uint16_t pulseTargets[3] = {};
uint16_t currentPulse[3] = {};

volatile uint8_t pending[8];
volatile bool haveCommand = false;
volatile uint32_t lastQuery = 0;
volatile uint8_t status[8] = {signature, 0, waiting, 0, 0, 0, 0, 0};
volatile uint8_t buttonPresses = 0;
bool rawButtonA = false;
bool buttonAArmed = false;
uint32_t buttonChangedAt = 0;

uint8_t servoChannel = 0;
uint16_t usedFrameTicks = 0;
bool pulseIsHigh = false;

struct Drive {
  int16_t target[2];
  int32_t counts[2];
  int32_t best[2];
  uint32_t lastProgress[2];
  uint32_t start;
  uint32_t lastTick;
  uint32_t brakingStart;
  uint32_t lastWheelMotion;
  int16_t power;
  int16_t velocity[2];
  uint32_t lastVelocityCommand;
  bool velocityMode;
  bool moving;
  bool braking;
} drive = {};

int8_t activeServo = -1;
uint32_t lastServoStep = 0;

ISR(TIMER3_COMPA_vect) {
  if (pulseIsHigh) {
    digitalWrite(servoPins[servoChannel], LOW);
    ++servoChannel;
    pulseIsHigh = false;
  }
  while (servoChannel < 3 && pulses[servoChannel] == 0) {
    ++servoChannel;
  }
  if (servoChannel == 3) {
    OCR3A = frameTicks - usedFrameTicks - 1;
    usedFrameTicks = 0;
    servoChannel = 0;
    return;
  }
  const uint16_t ticks = pulses[servoChannel] * 2;
  digitalWrite(servoPins[servoChannel], HIGH);
  OCR3A = ticks - 1;
  usedFrameTicks += ticks;
  pulseIsHigh = true;
}

void setMotionState(uint8_t state, uint8_t error = 0);

void setMotionState(uint8_t state, uint8_t error) {
  ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
    status[2] = state;
    status[3] = error;
    for (uint8_t n = 0; n < 2; ++n) {
      const uint16_t count = (uint16_t)constrain(drive.counts[n], -32767L, 32767L);
      status[4 + 2 * n] = lowByte(count);
      status[5 + 2 * n] = highByte(count);
    }
  }
}

void readCommand(int length) {
  if (length != 8) {
    while (Wire.available()) Wire.read();
    return;
  }
  uint8_t data[8];
  for (uint8_t n = 0; n < sizeof(data); ++n) {
    data[n] = Wire.read();
  }
  if (haveCommand && pending[1] == 0) return;  // Preserve a queued STOP.
  for (uint8_t n = 0; n < sizeof(data); ++n) {
    pending[n] = data[n];
  }
  haveCommand = true;
}

void sendStatus() {
  uint8_t snapshot[sizeof(status) + 1];
  for (uint8_t n = 0; n < sizeof(status); ++n) snapshot[n] = status[n];
  snapshot[sizeof(status)] = buttonPresses;
  lastQuery = millis();
  Wire.write(snapshot, sizeof(snapshot));
}

void motorPower(int16_t left, int16_t right) {
  if (armEndIsRearOfChassis) {
    motors.setSpeeds(-right, -left);
  } else {
    motors.setSpeeds(left, right);
  }
}

void stopMotion() {
  motorPower(0, 0);
  drive.moving = false;
  if (activeServo >= 0) {
    pulseTargets[activeServo] = currentPulse[activeServo];
    activeServo = -1;
  }
}

int16_t signedArgument(const uint8_t *bytes) {
  return (int16_t)((uint16_t)bytes[0] | ((uint16_t)bytes[1] << 8));
}

void handleCommand() {
  if (!haveCommand) return;
  uint8_t data[8];
  ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
    for (uint8_t n = 0; n < sizeof(data); ++n) data[n] = pending[n];
    haveCommand = false;
  }
  const int16_t first = signedArgument(data + 2);
  const int16_t second = signedArgument(data + 4);
  const int16_t third = signedArgument(data + 6);
  const uint32_t now = millis();
  if (data[1] == setVelocity) {
    if (!drive.moving || !drive.velocityMode || data[0] != status[1]) return;
    if (now - drive.lastVelocityCommand >= velocityLeaseMs) {
      stopMotion();
      setMotionState(failed, 7);
      return;
    }
    if (abs((long)first) > maxVelocityPower || abs((long)second) > maxVelocityPower || third != 0) {
      stopMotion();
      setMotionState(failed, 1);
      return;
    }
    const int16_t velocity[] = {first, second};
    for (uint8_t n = 0; n < 2; ++n) {
      if (!drive.velocity[n] || !velocity[n] || ((drive.velocity[n] > 0) != (velocity[n] > 0))) {
        drive.lastProgress[n] = now;
      }
      drive.velocity[n] = velocity[n];
    }
    drive.lastVelocityCommand = now;
    motorPower(first, second);
    return;
  }
  if (data[1] != 0 && data[0] == status[1]) return;
  const bool wasBusy = drive.moving || activeServo >= 0;
  stopMotion();
  ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
    status[1] = data[0];
    lastQuery = now;
    status[2] = active;
    status[3] = 0;
    if (data[1] == 1 || data[1] == startVelocity) {
      for (uint8_t n = 4; n < sizeof(status); ++n) status[n] = 0;
    }
  }
  if (data[1] == 0) {
    setMotionState(done);
    return;
  }
  if (wasBusy) {
    setMotionState(failed, 4);
    return;
  }
  if (data[1] == startVelocity && !first && !second && !third) {
    encoders.getCountsAndResetLeft();
    encoders.getCountsAndResetRight();
    drive = {};
    drive.start = drive.lastTick = drive.lastVelocityCommand = now;
    drive.velocityMode = true;
    drive.moving = true;
    return;
  }
  if (data[1] == 1 && abs((long)first) <= 8000 && abs((long)second) <= 8000
      && (first || second) && third >= 80 && third <= 280) {
    encoders.getCountsAndResetLeft();
    encoders.getCountsAndResetRight();
    drive = {};
    drive.target[0] = first;
    drive.target[1] = second;
    drive.lastProgress[0] = drive.lastProgress[1] = now;
    drive.start = drive.lastTick = now;
    drive.power = third;
    drive.moving = true;
    return;
  }
  if (data[1] == 2 && first >= 0 && first < 3) {
    if (second == 0) {
      ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
        pulses[first] = 0;
      }
      currentPulse[first] = 0;
      pulseTargets[first] = 0;
      setMotionState(done);
      return;
    }
    if (second >= minimumPulse[first] && second <= maximumPulse[first]) {
      activeServo = first;
      pulseTargets[first] = second;
      if (currentPulse[first] == 0) {
        currentPulse[first] = second;
        ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
          pulses[first] = second;
        }
      }
      return;
    }
  }
  setMotionState(failed, 1);
}

void updateServos(uint32_t now) {
  if (activeServo < 0 || now - lastServoStep < 20) return;
  lastServoStep = now;
  const uint8_t channel = activeServo;
  const int16_t delta = (int16_t)pulseTargets[channel] - (int16_t)currentPulse[channel];
  const int16_t step = constrain(delta, -15, 15);
  currentPulse[channel] += step;
  ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
    pulses[channel] = currentPulse[channel];
  }
  if (currentPulse[channel] == pulseTargets[channel]) {
    activeServo = -1;
    setMotionState(done);
  }
}

void updateDrive(uint32_t now) {
  if (!drive.moving || now - drive.lastTick < 20) return;
  drive.lastTick = now;
  const int16_t left = encoders.getCountsAndResetLeft();
  const int16_t right = encoders.getCountsAndResetRight();
  const int32_t delta[] = {
    armEndIsRearOfChassis ? -(int32_t)right : left,
    armEndIsRearOfChassis ? -(int32_t)left : right
  };
  drive.counts[0] += delta[0];
  drive.counts[1] += delta[1];
  if (drive.velocityMode) {
    if (now - drive.lastVelocityCommand >= velocityLeaseMs || now - drive.start > 12000) {
      stopMotion();
      setMotionState(failed, now - drive.lastVelocityCommand >= velocityLeaseMs ? 7 : 2);
      return;
    }
    for (uint8_t n = 0; n < 2; ++n) {
      if (!drive.velocity[n] || (drive.velocity[n] > 0 ? delta[n] > 0 : delta[n] < 0)) {
        drive.lastProgress[n] = now;
      } else if (now - drive.lastProgress[n] > 800) {
        stopMotion();
        setMotionState(failed, 3);
        return;
      }
    }
    setMotionState(active);
    return;
  }
  if (drive.braking) {
    if (left || right) drive.lastWheelMotion = now;
    if (now - drive.brakingStart >= 120 && now - drive.lastWheelMotion >= 80) {
      drive.moving = false;
      setMotionState(done);
    } else if (now - drive.brakingStart >= 450) {
      stopMotion();
      setMotionState(failed, 6);
    } else {
      setMotionState(active);
    }
    return;
  }
  if (now - drive.start > 12000) {
    stopMotion();
    setMotionState(failed, 2);
    return;
  }

  int32_t fractions[2] = {};
  int32_t remaining[2] = {};
  for (uint8_t n = 0; n < 2; ++n) {
    if (!drive.target[n]) continue;
    const int32_t travel = drive.target[n] > 0 ? drive.counts[n] : -drive.counts[n];
    remaining[n] = abs(drive.target[n]) - travel;
    fractions[n] = 1000L * travel / abs(drive.target[n]);
    if (travel > drive.best[n]) {
      drive.best[n] = travel;
      drive.lastProgress[n] = now;
    }
    if (remaining[n] > 10 && now - drive.lastProgress[n] > 800) {
      stopMotion();
      setMotionState(failed, 3);
      return;
    }
  }
  if (remaining[0] <= 10 && remaining[1] <= 10) {
    motorPower(0, 0);
    drive.braking = true;
    drive.brakingStart = drive.lastWheelMotion = now;
    setMotionState(active);
    return;
  }
  int16_t outputs[2] = {};
  const int16_t floorPower = min(drive.power, (int16_t)125);
  const int16_t ramp = min((uint32_t)drive.power, 80UL + (now - drive.start) / 4);
  for (uint8_t n = 0; n < 2; ++n) {
    if (remaining[n] <= 10) continue;
    const int16_t lower = min(floorPower, ramp);
    const int16_t upper = min(ramp, (int16_t)min(remaining[n] / 2 + lower, (int32_t)drive.power));
    int16_t trim = 0;
    if (remaining[1 - n] > 10) {
      trim = constrain((fractions[n] - fractions[1 - n]) / 6, -45L, 45L);
    }
    const int16_t power = constrain(upper - trim, lower, upper);
    outputs[n] = drive.target[n] > 0 ? power : -power;
  }
  motorPower(outputs[0], outputs[1]);
  setMotionState(active);
}

void updateButton(uint32_t now) {
  const bool pressed = buttonA.isPressed();
  if (pressed != rawButtonA) {
    rawButtonA = pressed;
    buttonChangedAt = now;
  }
  if (now - buttonChangedAt < 30) return;
  if (!pressed) {
    buttonAArmed = true;
  } else if (buttonAArmed) {
    buttonAArmed = false;
    if (++buttonPresses == 0) buttonPresses = 1;
  }
}

void setup() {
  for (const auto pin : servoPins) {
    pinMode(pin, OUTPUT);
    digitalWrite(pin, LOW);
  }
  motorPower(0, 0);
  encoders.getCountsAndResetLeft();
  encoders.getCountsAndResetRight();
  ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
    TCCR3A = 0;
    TCCR3B = 0;
    TCNT3 = 0;
    OCR3A = frameTicks - 1;
    TIFR3 = _BV(OCF3A);
    TIMSK3 = _BV(OCIE3A);
    TCCR3B = _BV(WGM32) | _BV(CS31);
  }
  Wire.begin(address);
  Wire.onReceive(readCommand);
  Wire.onRequest(sendStatus);
}

void loop() {
  handleCommand();
  const uint32_t now = millis();
  uint32_t query;
  ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
    query = lastQuery;
  }
  if ((drive.moving || activeServo >= 0) && (int32_t)(now - query) > 850) {
    stopMotion();
    setMotionState(failed, 5);
  }
  updateButton(now);
  updateServos(now);
  updateDrive(now);
}

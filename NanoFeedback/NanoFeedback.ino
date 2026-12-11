// Arduino Nano. USB serial to Pi. Share GND with the servo supply/Romi.
void setup() {
  Serial.begin(115200);
}

int filteredRead(uint8_t pin) {
  analogRead(pin);  // Let the ADC settle after changing channels.
  uint16_t total = 0;
  for (uint8_t n = 0; n < 4; ++n) {
    total += analogRead(pin);
  }
  return (total + 2) / 4;
}

void loop() {
  Serial.print(filteredRead(A0));  // Pitch position.
  Serial.print(',');
  Serial.print(filteredRead(A1));  // Lift position.
  Serial.print(',');
  Serial.println(filteredRead(A2));  // Gripper position.
  delay(40);
}

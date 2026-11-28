// esp32_detector.ino
// ESP32 + ADXL345: detect earthquake P-waves on the board itself, with no internet or server.
//
// Same wiring and sensor settings as hardware/logger (ADXL345 at 100 Hz, full resolution,
// read through its FIFO so the sample spacing is set by the sensor):
//   ADXL345 VCC -> 3V3, GND -> GND, SDA -> D21, SCL -> D22, CS -> 3V3, SDO -> GND
// Mount the board flat, so the ADXL345's z axis is vertical.
//
// What it does, 100 times a second (see node_dsp.h and ondevice/README.md):
//   band-pass 1-7 Hz -> STA/LTA trigger (or a check every 0.5 s in scan mode)
//   -> 15 features of a short window -> XGBoost score -> detection if score >= THRESHOLD
//
// Serial output at 115200 baud, one line per scored window:
//   #WIN,<sample>,<t0>,<score>,<alarm>
//   #DETECT,<sample>,<millis>,<score>         when a detection is made (LED on for 5 s)
// Set PRINT_SAMPLES to 1 to also stream seq,x,y,z like the logger, so the Pi can record
// the data and you can line up detections with BMKG's catalogue afterwards.
//
// The model and settings come from detector_config.h and model.h, written by
// ondevice/export_esp32.py. The ones in this folder were trained on SYNTHETIC data only,
// as a placeholder: train on your own noise and STEAD, then export again.
//
// Not for the Arduino Uno: the window buffers and trees need far more than its 2 KB of RAM.

#include <Wire.h>
#include "node_dsp.h"

#define PRINT_SAMPLES 0
#define LED_PIN 2           // the on-board LED on most ESP32 dev boards

const uint8_t ADXL345_ADDR = 0x53;
const uint8_t REG_DEVID = 0x00, REG_BW_RATE = 0x2C, REG_POWER_CTL = 0x2D, REG_DATA_FORMAT = 0x31;
const uint8_t REG_DATAX0 = 0x32, REG_FIFO_CTL = 0x38, REG_FIFO_STATUS = 0x39;
const float G_PER_COUNT = 0.0039f;  // full resolution: 3.9 mg per count on every range

static node_t node;                // about 20 KB for a 3 s window, so kept off the stack
uint32_t seq = 0;
uint32_t ledOffAt = 0;
uint8_t i2cErrors = 0;

bool writeReg(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(ADXL345_ADDR);
  Wire.write(reg);
  Wire.write(value);
  return Wire.endTransmission() == 0;
}

int readReg(uint8_t reg) {
  Wire.beginTransmission(ADXL345_ADDR);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return -1;
  if (Wire.requestFrom(ADXL345_ADDR, (uint8_t)1) != 1) return -1;
  return Wire.read();
}

bool initSensor() {
  if (readReg(REG_DEVID) != 0xE5) return false;
  bool ok = true;
  ok &= writeReg(REG_POWER_CTL, 0x00);   // standby while configuring
  ok &= writeReg(REG_BW_RATE, 0x0A);     // 100 Hz, the rate the model was trained at
  ok &= writeReg(REG_DATA_FORMAT, 0x0B); // full resolution, +/-16 g
  ok &= writeReg(REG_FIFO_CTL, 0x00);    // clear the FIFO
  ok &= writeReg(REG_FIFO_CTL, 0x80 | 16);
  ok &= writeReg(REG_POWER_CTL, 0x08);   // measure
  return ok;
}

void startSensor() {
  while (!initSensor()) {
    Serial.println("#ERROR ADXL345 not found at 0x53 - check wiring (SDA->D21, SCL->D22)");
    delay(1000);
  }
  node_init(&node);  // filters and trigger start fresh after a sensor restart
  Serial.printf("#DETECTOR mode=%s window_n=%d threshold=%.3f warmup_s=%d\n",
                MODE_SCAN ? "scan" : "trigger", WINDOW_N, (double)THRESHOLD, WARMUP_N / FS);
}

void setup() {
  Serial.begin(115200);
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);
  Wire.begin();
  Wire.setClock(400000);
  startSensor();
}

void handleSample(int16_t x, int16_t y, int16_t z) {
#if PRINT_SAMPLES
  Serial.printf("%lu,%d,%d,%d\n", (unsigned long)seq, x, y, z);
#endif
  seq++;
  node_result_t r;
  if (node_push(&node, x * G_PER_COUNT, y * G_PER_COUNT, z * G_PER_COUNT, &r)) {
    Serial.printf("#WIN,%ld,%ld,%.3f,%d\n", r.decide, r.t0, r.score, r.alarm);
    if (r.alarm) {
      Serial.printf("#DETECT,%ld,%lu,%.3f\n", r.decide, (unsigned long)millis(), r.score);
      digitalWrite(LED_PIN, HIGH);
      ledOffAt = millis() + 5000;
    }
  }
}

void loop() {
  if (ledOffAt && (int32_t)(millis() - ledOffAt) >= 0) {
    digitalWrite(LED_PIN, LOW);
    ledOffAt = 0;
  }
  int status = readReg(REG_FIFO_STATUS);
  if (status < 0) {
    if (++i2cErrors >= 5) {
      Serial.println("#WARN I2C error, re-initialising sensor");
      startSensor();
      i2cErrors = 0;
    }
    return;
  }
  i2cErrors = 0;
  uint8_t waiting = status & 0x3F;
  if (waiting >= 32) Serial.println("#WARN fifo_overflow");
  for (uint8_t i = 0; i < waiting; i++) {
    Wire.beginTransmission(ADXL345_ADDR);
    Wire.write(REG_DATAX0);
    if (Wire.endTransmission(false) != 0) return;
    if (Wire.requestFrom(ADXL345_ADDR, (uint8_t)6) != 6) return;
    uint8_t b[6];
    for (uint8_t k = 0; k < 6; k++) b[k] = Wire.read();
    handleSample((int16_t)((b[1] << 8) | b[0]), (int16_t)((b[3] << 8) | b[2]), (int16_t)((b[5] << 8) | b[4]));
  }
}

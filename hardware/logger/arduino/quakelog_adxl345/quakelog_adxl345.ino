#include <Wire.h>
#if defined(ARDUINO_ARCH_AVR)
#include <avr/wdt.h>
#else

#define wdt_reset()
#define wdt_disable()
#define wdt_enable(x)
#endif

const uint8_t ADXL345_ADDR = 0x53;

const uint8_t REG_DEVID = 0x00;  // always reads 0xE5 on a real ADXL345
const uint8_t REG_BW_RATE = 0x2C;  // output data rate
const uint8_t REG_POWER_CTL = 0x2D;  // standby / measure
const uint8_t REG_DATA_FORMAT = 0x31;  // range and resolution
const uint8_t REG_DATAX0 = 0x32;  // first of 6 data bytes (X0 X1 Y0 Y1 Z0 Z1)
const uint8_t REG_FIFO_CTL = 0x38;  // FIFO mode
const uint8_t REG_FIFO_STATUS = 0x39;  // number of samples waiting in the FIFO

const uint8_t RATE_100HZ = 0x0A;  // 100 Hz, the same rate as STEAD waveforms

const uint8_t FORMAT_16G_FR = 0x0B;
const uint8_t FIFO_STREAM = 0x80;
const uint8_t MEASURE = 0x08;

uint32_t seq = 0; // sample counter
uint8_t i2cErrors = 0; // consecutive I2C failures

bool writeReg(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(ADXL345_ADDR);
  Wire.write(reg);
  Wire.write(value);
  return Wire.endTransmission() == 0;
}

// Returns -1 on I2C failure, otherwise the register value.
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
  ok &= writeReg(REG_POWER_CTL, 0x00);
  ok &= writeReg(REG_BW_RATE, RATE_100HZ);
  ok &= writeReg(REG_DATA_FORMAT, FORMAT_16G_FR);
  ok &= writeReg(REG_FIFO_CTL, 0x00);
  ok &= writeReg(REG_FIFO_CTL, FIFO_STREAM | 16);
  ok &= writeReg(REG_POWER_CTL, MEASURE);
  return ok;
}

void startSensor() {
  while (!initSensor()) {
    Serial.println(F("#ERROR ADXL345 not found at 0x53 - check wiring"));
    wdt_reset();
    delay(1000);
  }
  Serial.println(F("#QUAKELOG v1 senso r= ADXL345 rate_hz=100 range_g=16 full_res=1 scale_g_per_count = 0.0039"));
}

void setup() {
  wdt_disable();
  Serial.begin(115200);
  Wire.begin(); // Uno: A4/A5. ESP32: D21/D22 by default
  Wire.setClock(400000); // fast I2C so draining the FIFO never falls behind
#if defined(ARDUINO_ARCH_AVR)
  Wire.setWireTimeout(25000, true); // a loose wire must not freeze the bus forever (needs Arduino AVR core 1.8.3+)
#endif
  wdt_enable(WDTO_2S); // if the loop ever hangs for 2 s, the Uno reboots itself
  startSensor();
}

void loop() {
  wdt_reset();

  int status = readReg(REG_FIFO_STATUS);
  if (status < 0) {
    // Sensor stopped answering (loose wire, glitch). Re-initialise after a few failures.
    if (++i2cErrors >= 5) {
      Serial.println(F("#WARN I2C error, re-initialising sensor"));
      startSensor();
      i2cErrors = 0;
    }
    return;
  }
  i2cErrors = 0;

  uint8_t waiting = status & 0x3F;
  if (waiting >= 32) {
    // FIFO filled up, so older samples were overwritten and some were lost.
    Serial.println(F("#WARN fifo_overflow"));
  }

  for (uint8_t i = 0; i < waiting; i++) {
    // Reading all 6 data bytes in one go pops one sample off the FIFO.
    Wire.beginTransmission(ADXL345_ADDR);
    Wire.write(REG_DATAX0);
    if (Wire.endTransmission(false) != 0) return;
    if (Wire.requestFrom(ADXL345_ADDR, (uint8_t)6) != 6) return;
    uint8_t b[6];
    for (uint8_t k = 0; k < 6; k++) b[k] = Wire.read();
    int16_t x = (int16_t)((b[1] << 8) | b[0]);
    int16_t y = (int16_t)((b[3] << 8) | b[2]);
    int16_t z = (int16_t)((b[5] << 8) | b[4]);

    Serial.print(seq++);
    Serial.print(',');
    Serial.print(x);
    Serial.print(',');
    Serial.print(y);
    Serial.print(',');
    Serial.println(z);
  }
}

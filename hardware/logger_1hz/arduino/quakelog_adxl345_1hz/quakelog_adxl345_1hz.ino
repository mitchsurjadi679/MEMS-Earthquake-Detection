// quakelog_adxl345_1hz.ino
// Arduino Uno or ESP32 + ADXL345: stream 3-axis acceleration at 1 reading per second over USB serial.
// The sensor still samples at 100 Hz; every 100 samples are averaged into one output line.
// Averaging (rather than keeping 1 sample in 100) stops faster vibration from aliasing into
// fake slow motion. The trade-off: shaking faster than about 0.5 Hz, including earthquake
// P and S waves, averages out and does not show up in this data.
// The same sketch works on both boards; pick "Arduino Uno" or "ESP32 Dev Module" in the IDE.
//
// Wiring (I2C):
//                   Arduino Uno    ESP32
//   ADXL345 VCC  -> 3.3V           3V3   (not 5V)
//   ADXL345 GND  -> GND            GND
//   ADXL345 SDA  -> A4             D21
//   ADXL345 SCL  -> A5             D22
//   ADXL345 CS   -> 3.3V           3V3   (selects I2C mode; many boards already do this)
//   ADXL345 SDO  -> GND            GND   (sets I2C address 0x53; many boards already do this)
//
// Output, one line per second at 115200 baud (same seq,x,y,z format as the 100 Hz sketch):
//   seq,x,y,z        e.g.  1234,-312,498,25607
//   seq = output line counter since the Arduino booted (lets the Pi spot dropped lines)
//   x,y,z = SUM of the 100 raw readings in that second, in units of 0.000039 g (about 25,600 = 1 g)
// Sending the sum rather than a rounded mean keeps the extra precision averaging gives
// (the mean of 100 readings resolves well below one 0.0039 g count) while staying a whole
// number, which is what the Pi logger expects. The Pi's scale must be set to 0.000039 g to match.
// Lines starting with '#' are status messages, not data.
//
// Why the FIFO: the ADXL345 samples on its own clock and queues readings in a 32-entry FIFO.
// We just drain that queue, so the sample spacing is set by the sensor, not by loop timing.
// (A loop with delay(10) runs a little slower than 100 Hz, because reading and printing
// take time too, so it slowly drifts and repeats or skips sensor readings.)

#include <Wire.h>
#if defined(ARDUINO_ARCH_AVR)
#include <avr/wdt.h>
#else
// The ESP32 has no AVR watchdog; these make the watchdog calls below do nothing there.
#define wdt_reset()
#define wdt_disable()
#define wdt_enable(x)
#endif

const uint8_t ADXL345_ADDR = 0x53;

// ADXL345 register addresses (datasheet, Table 19)
const uint8_t REG_DEVID       = 0x00;  // always reads 0xE5 on a real ADXL345
const uint8_t REG_BW_RATE     = 0x2C;  // output data rate
const uint8_t REG_POWER_CTL   = 0x2D;  // standby / measure
const uint8_t REG_DATA_FORMAT = 0x31;  // range and resolution
const uint8_t REG_DATAX0      = 0x32;  // first of 6 data bytes (X0 X1 Y0 Y1 Z0 Z1)
const uint8_t REG_FIFO_CTL    = 0x38;  // FIFO mode
const uint8_t REG_FIFO_STATUS = 0x39;  // number of samples waiting in the FIFO

const uint8_t RATE_100HZ   = 0x0A;  // 100 Hz, the same rate as STEAD waveforms
// FULL_RES bit set, range +/-16 g. In full resolution every range has the same 0.0039 g step,
// so +/-16 g is just as sensitive as +/-2 g but never clips. Same setting as your earlier tests.
const uint8_t FORMAT_16G_FR = 0x0B;
const uint8_t FIFO_STREAM  = 0x80;  // stream mode: keep the newest 32 samples
const uint8_t MEASURE      = 0x08;
const uint8_t AVERAGE_N    = 100;   // 100 samples at 100 Hz = 1 output line per second

uint32_t seq = 0;          // output line counter
int32_t sumX = 0, sumY = 0, sumZ = 0;  // running sums for the current second
uint8_t nSum = 0;          // samples in the sums so far
uint8_t i2cErrors = 0;     // consecutive I2C failures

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
  ok &= writeReg(REG_POWER_CTL, 0x00);              // standby while configuring
  ok &= writeReg(REG_BW_RATE, RATE_100HZ);
  ok &= writeReg(REG_DATA_FORMAT, FORMAT_16G_FR);
  ok &= writeReg(REG_FIFO_CTL, 0x00);               // bypass mode clears the FIFO
  ok &= writeReg(REG_FIFO_CTL, FIFO_STREAM | 16);
  ok &= writeReg(REG_POWER_CTL, MEASURE);           // start sampling
  return ok;
}

void startSensor() {
  while (!initSensor()) {
    Serial.println(F("#ERROR ADXL345 not found at 0x53 - check wiring (Uno: SDA->A4, SCL->A5; ESP32: SDA->D21, SCL->D22)"));
    wdt_reset();
    delay(1000);
  }
  sumX = sumY = sumZ = 0;  // start a fresh second after (re)initialising
  nSum = 0;
  Serial.println(F("#QUAKELOG v1 sensor=ADXL345 rate_hz=1 summed_from_hz=100 range_g=16 full_res=1 scale_g_per_count=0.000039"));
}

void setup() {
  wdt_disable();
  Serial.begin(115200);
  Wire.begin();           // Uno: A4/A5. ESP32: D21/D22 by default
  Wire.setClock(400000);  // fast I2C so draining the FIFO never falls behind
#if defined(ARDUINO_ARCH_AVR)
  Wire.setWireTimeout(25000, true);  // a loose wire must not freeze the bus forever (needs Arduino AVR core 1.8.3+)
#endif
  wdt_enable(WDTO_2S);    // if the loop ever hangs for 2 s, the Uno reboots itself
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

    sumX += x;
    sumY += y;
    sumZ += z;
    if (++nSum < AVERAGE_N) continue;

    Serial.print(seq++);
    Serial.print(',');
    Serial.print(sumX);
    Serial.print(',');
    Serial.print(sumY);
    Serial.print(',');
    Serial.println(sumZ);
    sumX = sumY = sumZ = 0;
    nSum = 0;
  }
}

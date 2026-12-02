/*
 * NexaCare ESP32 WiFi Vitals Sender (MAX30102 + DS18B20)
 * ------------------------------------------------------
 * Reads real Heart Rate (bpm) & SpO2 (%) from MAX30102 (I2C)
 * and Body Temperature (°C) from DS18B20 (OneWire), then sends them
 * over WiFi via HTTP POST to the NexaCare FastAPI server so they flow
 * directly into the ML prediction (pipe.pkl) and clinical agent.
 *
 * Required Arduino IDE Libraries (Install via Library Manager):
 *   1. "SparkFun MAX3010x Pulse and Proximity Sensor Library"
 *   2. "OneWire" by Paul Stoffregen
 *   3. "DallasTemperature" by Miles Burton
 *
 * Wiring (ESP32 DevKit):
 *   MAX30102: VIN -> 3.3V, GND -> GND, SDA -> GPIO 21, SCL -> GPIO 22
 *   DS18B20 : VCC -> 3.3V, GND -> GND, DATA -> GPIO 4 (with 4.7k pull-up to 3.3V)
 */

#include <WiFi.h>
#include <HTTPClient.h>
#include <Wire.h>
#include "MAX30105.h"
#include "spo2_algorithm.h"
#include <OneWire.h>
#include <DallasTemperature.h>

// ======= CONFIGURATION =======
const char* WIFI_SSID     = "YOUR_WIFI_SSID";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";

// Replace 192.168.1.100 with your laptop/PC's IPv4 address on the same WiFi
const char* SERVER_URL    = "http://192.168.1.100:8000/hardware/vitals";
const char* DEVICE_ID     = "esp32-band-01";

// Pin definitions
#define DS18B20_PIN 4
#define I2C_SDA_PIN 21
#define I2C_SCL_PIN 22

// Sensor instances
MAX30105 particleSensor;
OneWire oneWire(DS18B20_PIN);
DallasTemperature tempSensor(&oneWire);

// MAX30102 SpO2 & HR buffers (100 samples)
const int32_t BUFFER_LENGTH = 100;
uint32_t irBuffer[BUFFER_LENGTH];
uint32_t redBuffer[BUFFER_LENGTH];

int32_t spo2 = 0;
int8_t  validSPO2 = 0;
int32_t heartRate = 0;
int8_t  validHeartRate = 0;

void connectWiFi() {
  if (WiFi.status() == WL_CONNECTED) return;

  Serial.print("Connecting to WiFi: ");
  Serial.println(WIFI_SSID);
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  int attempts = 0;
  while (WiFi.status() != WL_CONNECTED && attempts < 30) {
    delay(500);
    Serial.print(".");
    attempts++;
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("\nWiFi Connected!");
    Serial.print("ESP32 IP: ");
    Serial.println(WiFi.localIP());
  } else {
    Serial.println("\nWiFi connection failed. Will retry...");
  }
}

void sendVitalsToServer(float hr, float spo2Val, float bodyTemp) {
  if (WiFi.status() != WL_CONNECTED) {
    connectWiFi();
    if (WiFi.status() != WL_CONNECTED) return;
  }

  char payload[192];
  snprintf(
    payload,
    sizeof(payload),
    "{\"heart_rate\":%.1f,\"oxygen_saturation\":%.1f,\"body_temperature\":%.1f,\"device_id\":\"%s\"}",
    hr,
    spo2Val,
    bodyTemp,
    DEVICE_ID
  );

  HTTPClient http;
  http.begin(SERVER_URL);
  http.addHeader("Content-Type", "application/json");
  http.setTimeout(5000);

  int httpCode = http.POST(payload);
  if (httpCode > 0) {
    String response = http.getString();
    Serial.printf("[POST %d] %s -> %s\n", httpCode, payload, response.c_str());
  } else {
    Serial.printf("[POST ERROR] %s\n", http.errorToString(httpCode).c_str());
  }
  http.end();
}

void setup() {
  Serial.begin(115200);
  delay(500);

  connectWiFi();

  // Initialize DS18B20
  tempSensor.begin();
  Serial.println("DS18B20 initialized.");

  // Initialize MAX30102 over I2C
  Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN);
  if (!particleSensor.begin(Wire, I2C_SPEED_FAST)) {
    Serial.println("ERROR: MAX30102 not found! Check SDA (GPIO 21), SCL (GPIO 22), and 3.3V wiring.");
    while (1) {
      delay(1000);
    }
  }

  // Recommended SparkFun settings for HR + SpO2 algorithm
  byte ledBrightness = 60;  // 0=Off to 255=50mA
  byte sampleAverage = 4;   // 1, 2, 4, 8, 16, 32
  byte ledMode = 2;         // 2 = Red + IR (required for SpO2)
  int  sampleRate = 100;    // 50, 100, 200, 400, 800, 1000, 1600, 3200
  int  pulseWidth = 411;    // 69, 118, 215, 411
  int  adcRange = 4096;     // 2048, 4096, 8192, 16384
  particleSensor.setup(ledBrightness, sampleAverage, ledMode, sampleRate, pulseWidth, adcRange);

  Serial.println("Collecting initial 100 samples from MAX30102...");
  for (int i = 0; i < BUFFER_LENGTH; i++) {
    while (!particleSensor.available()) {
      particleSensor.check();
    }
    redBuffer[i] = particleSensor.getRed();
    irBuffer[i]  = particleSensor.getIR();
    particleSensor.nextSample();
  }

  maxim_heart_rate_and_oxygen_saturation(
    irBuffer, BUFFER_LENGTH, redBuffer,
    &spo2, &validSPO2, &heartRate, &validHeartRate
  );
}

void loop() {
  // Shift first 75 samples and collect 25 new samples (~1 second window)
  for (int i = 25; i < BUFFER_LENGTH; i++) {
    redBuffer[i - 25] = redBuffer[i];
    irBuffer[i - 25]  = irBuffer[i];
  }

  for (int i = 75; i < BUFFER_LENGTH; i++) {
    while (!particleSensor.available()) {
      particleSensor.check();
    }
    redBuffer[i] = particleSensor.getRed();
    irBuffer[i]  = particleSensor.getIR();
    particleSensor.nextSample();
  }

  // Calculate HR and SpO2
  maxim_heart_rate_and_oxygen_saturation(
    irBuffer, BUFFER_LENGTH, redBuffer,
    &spo2, &validSPO2, &heartRate, &validHeartRate
  );

  // Read DS18B20 temperature
  tempSensor.requestTemperatures();
  float bodyTemp = tempSensor.getTempCByIndex(0);

  uint32_t latestIR = irBuffer[BUFFER_LENGTH - 1];
  bool fingerPresent = (latestIR >= 50000);
  bool tempValid = (bodyTemp != DEVICE_DISCONNECTED_C && bodyTemp >= 15.0 && bodyTemp <= 45.0);
  bool hrValid   = (validHeartRate == 1 && heartRate >= 30 && heartRate <= 220);
  bool spo2Valid = (validSPO2 == 1 && spo2 >= 50 && spo2 <= 100);

  Serial.printf(
    "IR=%lu | HR=%ld (valid=%d) | SpO2=%ld (valid=%d) | Temp=%.2f C\n",
    latestIR, heartRate, validHeartRate, spo2, validSPO2, bodyTemp
  );

  if (!fingerPresent) {
    Serial.println("-> Place finger steadily on MAX30102 sensor...");
    return;
  }

  if (hrValid && spo2Valid && tempValid) {
    sendVitalsToServer((float)heartRate, (float)spo2, bodyTemp);
  } else {
    Serial.println("-> Waiting for stable MAX30102 + DS18B20 readings...");
  }
}
   
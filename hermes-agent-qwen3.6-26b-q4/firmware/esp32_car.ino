/*
 * ESP32-CAM Autonomous RC Car
 *
 * Features:
 * - MJPEG video streaming over HTTP
 * - Motor control via HTTP POST /drive
 * - Status endpoint /status
 * - LED indicator for connection state
 *
 * Wiring (ESP32-CAM AI-Thinker):
 *   Camera: Built-in (OV2640 on pins 3,4,5,6,7,15,16,18,21,22,23,25)
 *   LED: GPIO 4 (built-in, active LOW)
 *   Motor Driver (L298N/TB6612):
 *     Left motor:  IN1 -> GPIO 12, IN2 -> GPIO 13
 *     Right motor: IN3 -> GPIO 14, IN5 -> GPIO 27 (or 16)
 *     ENA/ENB: PWM via GPIO 2 / GPIO 15 (optional speed control)
 *     GND: Common ground with ESP32 (IMPORTANT!)
 *   Power: 5V external supply to motor driver, 3.3V to ESP32 via USB
 *
 * IMPORTANT: Use separate power for motors! Common ground is essential.
 * Use a level shifter if motor driver is 5V logic.
 */

#include <WiFi.h>
#include <WebServer.h>
#include <ESPmDNS.h>
#include <base64.h>
#include "camera_pins.h"
#include "camera.h"

// ==================== CONFIGURATION ====================
const char* ssid = "YOUR_WIFI_SSID";
const char* password = "YOUR_WIFI_PASSWORD";

// Server configuration
const int httpPort = 80;
const int streamPort = 81;  // Separate port for streaming (optional)

// Motor pins - adjust for your setup
// Using L298N motor driver
#define LEFT_MOTOR_IN1  12
#define LEFT_MOTOR_IN2  13
#define RIGHT_MOTOR_IN3 14
#define RIGHT_MOTOR_IN4 27  // GPIO 16 is also an option

// PWM speed control pins (optional - for variable speed)
#define LEFT_MOTOR_EN   2   // PWM channel for left motor speed
#define RIGHT_MOTOR_EN  15  // PWM channel for right motor speed

// LED pin (built-in on ESP32-CAM, active LOW)
#define LED_PIN 4

// ==================== GLOBALS ====================
WebServer server(httpPort);

// Motor state
enum MotorState { STOP, FORWARD, BACKWARD, LEFT, RIGHT };
MotorState currentState = STOP;

// Speed (0-255 for PWM, or just on/off)
int currentSpeed = 200;

// WiFi status
bool wifiConnected = false;
unsigned long lastPingTime = 0;

// ==================== MOTOR CONTROL ====================
void initMotors() {
  pinMode(LEFT_MOTOR_IN1, OUTPUT);
  pinMode(LEFT_MOTOR_IN2, OUTPUT);
  pinMode(RIGHT_MOTOR_IN3, OUTPUT);
  pinMode(RIGHT_MOTOR_IN4, OUTPUT);

  // Optional: PWM for speed control
  // ledcSetup(0, 1000, 8);  // Channel 0, 1kHz, 8-bit
  // ledcAttachPin(LEFT_MOTOR_EN, 0);
  // ledcSetup(1, 1000, 8);  // Channel 1, 1kHz, 8-bit
  // ledcAttachPin(RIGHT_MOTOR_EN, 1);

  stopMotors();
}

void stopMotors() {
  digitalWrite(LEFT_MOTOR_IN1, LOW);
  digitalWrite(LEFT_MOTOR_IN2, LOW);
  digitalWrite(RIGHT_MOTOR_IN3, LOW);
  digitalWrite(RIGHT_MOTOR_IN4, LOW);
  currentState = STOP;
}

void forward(int speed = 200) {
  digitalWrite(LEFT_MOTOR_IN1, HIGH);
  digitalWrite(LEFT_MOTOR_IN2, LOW);
  digitalWrite(RIGHT_MOTOR_IN3, HIGH);
  digitalWrite(RIGHT_MOTOR_IN4, LOW);
  // ledcWrite(0, speed);
  // ledcWrite(1, speed);
  currentState = FORWARD;
  currentSpeed = speed;
}

void backward(int speed = 150) {
  digitalWrite(LEFT_MOTOR_IN1, LOW);
  digitalWrite(LEFT_MOTOR_IN2, HIGH);
  digitalWrite(RIGHT_MOTOR_IN3, LOW);
  digitalWrite(RIGHT_MOTOR_IN4, HIGH);
  // ledcWrite(0, speed);
  // ledcWrite(1, speed);
  currentState = BACKWARD;
  currentSpeed = speed;
}

void turnLeft(int speed = 180) {
  // Differential steering: right motor forward, left motor backward/slow
  digitalWrite(LEFT_MOTOR_IN1, LOW);
  digitalWrite(LEFT_MOTOR_IN2, HIGH);
  digitalWrite(RIGHT_MOTOR_IN3, HIGH);
  digitalWrite(RIGHT_MOTOR_IN4, LOW);
  currentState = LEFT;
  currentSpeed = speed;
}

void turnRight(int speed = 180) {
  // Differential steering: left motor forward, right motor backward/slow
  digitalWrite(LEFT_MOTOR_IN1, HIGH);
  digitalWrite(LEFT_MOTOR_IN2, LOW);
  digitalWrite(RIGHT_MOTOR_IN3, LOW);
  digitalWrite(RIGHT_MOTOR_IN4, HIGH);
  currentState = RIGHT;
  currentSpeed = speed;
}

// ==================== HTTP HANDLERS ====================

// MJPEG streaming endpoint
void handleStream() {
  server.sendHeader("Connection", "close");
  server.sendHeader("Access-Control-Allow-Origin", "*");
  server.send(200, "multipart/x-mixed-replace; boundary=frame", "");

  while (true) {
    camera_fb_t* fb = esp_camera_fb_get();
    if (!fb) {
      Serial.println("Camera capture failed");
      break;
    }

    // Send frame header
    server.sendContent("----frame\r\n");
    server.sendContent("Content-Type: image/jpeg\r\n");
    server.sendContent("Content-Length: ");
    server.sendContent(String(fb->len));
    server.sendContent("\r\n\r\n");

    // Send frame data
    uint8_t* buf = (uint8_t*)fb->buf;
    size_t remaining = fb->len;
    size_t maxPerSend = 1024;

    while (remaining > 0) {
      size_t sendSize = remaining > maxPerSend ? maxPerSend : remaining;
      server.sendContent(buf, sendSize);
      buf += sendSize;
      remaining -= sendSize;
    }

    server.sendContent("\r\n");

    esp_camera_fb_return(fb);

    // Check if client is still connected
    if (!server.client().connected()) {
      break;
    }
  }
}

// Single JPEG frame endpoint (for vision processing)
void handleSnapshot() {
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    server.send(500, "text/plain", "Camera capture failed");
    return;
  }

  server.sendHeader("Access-Control-Allow-Origin", "*");
  server.send(fb->len, "image/jpeg", (char*)fb->buf);
  esp_camera_fb_return(fb);
}

// Drive command endpoint
// POST /drive with JSON body: {"action": "forward|backward|left|right|stop", "speed": 200}
void handleDrive() {
  if (server.method() != HTTP_POST) {
    server.send(405, "text/plain", "Method not allowed");
    return;
  }

  String json = server.arg("plain");
  server.send(200, "application/json", "{\"status\":\"received\"}");

  // Parse JSON manually (simple parser to avoid ArduinoJson dependency)
  String action = extractJSONString(json, "action");
  int speed = extractJSONInt(json, "speed");
  if (speed <= 0 || speed > 255) speed = currentSpeed;

  if (action == "forward") {
    forward(speed);
  } else if (action == "backward") {
    backward(speed);
  } else if (action == "left") {
    turnLeft(speed);
  } else if (action == "right") {
    turnRight(speed);
  } else if (action == "stop") {
    stopMotors();
  } else if (action == "set_speed") {
    currentSpeed = speed;
  } else {
    server.send(400, "application/json", "{\"error\":\"unknown action\"}");
    return;
  }

  digitalWrite(LED_PIN, LOW);  // Blink LED on command
  delay(50);
  digitalWrite(LED_PIN, HIGH);
}

// Status endpoint
void handleStatus() {
  String status = "{";
  status += "\"wifi\":" + String(wifiConnected ? "true" : "false");
  status += ",\"ip\":\"" + WiFi.localIP().toString() + "\"";
  status += ",\"action\":\"" + actionToString(currentState) + "\"";
  status += ",\"speed\":" + String(currentSpeed);
  status += ",\"rssi\":" + String(WiFi.RSSI());
  status += "}";
  server.send(200, "application/json", status);
}

// Health check / ping
void handlePing() {
  server.send(200, "text/plain", "OK");
}

// ==================== HELPER FUNCTIONS ====================
String extractJSONString(String json, const char* key) {
  int start = json.indexOf("\"" + String(key) + "\":\"");
  if (start == -1) return "";
  start += (String(key).length() + 4);
  int end = json.indexOf("\"", start);
  if (end == -1) return "";
  return json.substring(start, end);
}

int extractJSONInt(String json, const char* key) {
  int start = json.indexOf("\"" + String(key) + "\":");
  if (start == -1) return 0;
  start += String(key).length() + 3;
  return json.substring(start).toInt();
}

String actionToString(MotorState state) {
  switch (state) {
    case STOP: return "stop";
    case FORWARD: return "forward";
    case BACKWARD: return "backward";
    case LEFT: return "left";
    case RIGHT: return "right";
    default: return "unknown";
  }
}

// ==================== SETUP & LOOP ====================
void setup() {
  Serial.begin(115200);
  Serial.setDebugOutput(true);
  Serial.println("\n\n=== ESP32-CAM Autonomous Car ===");

  // Initialize LED
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, HIGH);  // OFF (active LOW)

  // Initialize motors
  initMotors();
  Serial.println("Motors initialized");

  // Initialize camera
  initCamera();
  Serial.println("Camera initialized");

  // Connect to WiFi
  WiFi.mode(WIFI_STA);
  WiFi.begin(ssid, password);

  Serial.print("Connecting to WiFi");
  int attempts = 0;
  while (WiFi.status() != WL_CONNECTED && attempts < 30) {
    delay(500);
    Serial.print(".");
    attempts++;
  }

  if (WiFi.status() == WL_CONNECTED) {
    wifiConnected = true;
    Serial.println("\nConnected! IP: " + WiFi.localIP().toString());
    digitalWrite(LED_PIN, LOW);  // LED ON
    delay(200);
    digitalWrite(LED_PIN, HIGH);
  } else {
    Serial.println("\nWiFi connection failed!");
    // Blink LED rapidly to indicate error
    for (int i = 0; i < 5; i++) {
      digitalWrite(LED_PIN, LOW);
      delay(100);
      digitalWrite(LED_PIN, HIGH);
      delay(100);
    }
  }

  // mDNS
  if (MDNS.begin("esp32car")) {
    Serial.println("mDNS started: esp32car.local");
    MDNS.addService("http", "tcp", httpPort);
  }

  // Setup HTTP routes
  server.on("/stream", handleStream);
  server.on("/snapshot", handleSnapshot);
  server.on("/drive", handleDrive);
  server.on("/status", handleStatus);
  server.on("/ping", handlePing);

  // Root - show info page
  server.on("/", []() {
    String html = "<html><head><title>ESP32-CAM Car</title></head><body>";
    html += "<h1>ESP32-CAM Autonomous Car</h1>";
    html += "<p>IP: " + WiFi.localIP().toString() + "</p>";
    html += "<p>Stream: <a href=\"/stream\">/stream</a></p>";
    html += "<p>Snapshot: <a href=\"/snapshot\">/snapshot</a></p>";
    html += "<p>Status: <a href=\"/status\">/status</a></p>";
    html += "<p>Drive: POST /drive {\"action\":\"forward\",\"speed\":200}</p>";
    html += "</body></html>";
    server.send(200, "text/html", html);
  });

  server.begin();
  Serial.println("HTTP server started on port " + String(httpPort));
  Serial.println("Ready!");
}

void loop() {
  server.handleClient();

  // WiFi reconnection check
  if (WiFi.status() != WL_CONNECTED) {
    if (wifiConnected) {
      Serial.println("WiFi disconnected! Reconnecting...");
      wifiConnected = false;
    }
    WiFi.reconnect();
    if (WiFi.status() == WL_CONNECTED) {
      wifiConnected = true;
      Serial.println("Reconnected! IP: " + WiFi.localIP().toString());
    }
  }

  // Auto-stop if no command received for 5 seconds (safety)
  // Uncomment if you want auto-stop behavior
  /*
  unsigned long now = millis();
  if (now - lastPingTime > 5000 && currentState != STOP) {
    Serial.println("Auto-stop: no commands received");
    stopMotors();
  }
  */

  delay(10);
}

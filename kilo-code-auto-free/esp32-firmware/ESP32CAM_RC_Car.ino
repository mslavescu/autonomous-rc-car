/**
 * ESP32-CAM RC Car Firmware
 * - MJPEG video streaming to Python server
 * - WiFi motor control via HTTP GET endpoints
 * - Receives /forward, /backward, /left, /right, /stop commands
 */

#include <WiFi.h>
#include <WebServer.h>
#include <esp_camera.h>

// ===== CONFIGURATION =====
const char *WIFI_SSID = "YOUR_WIFI_SSID";
const char *WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
const char *SERVER_HOST = "http://192.168.1.100:5000";  // Python server IP
const int SERVER_PORT = 5000;

// ===== CAMERA PINOUT (AI-Thinker ESP32-CAM) =====
#define PWDN_GPIO_NUM    32
#define RESET_GPIO_NUM   -1
#define XCLK_GPIO_NUM    0
#define SIOD_GPIO_NUM    26
#define SIOC_GPIO_NUM    27
#define Y9_GPIO_NUM      35
#define Y8_GPIO_NUM      34
#define Y7_GPIO_NUM      39
#define Y6_GPIO_NUM      36
#define Y5_GPIO_NUM      21
#define Y4_GPIO_NUM      19
#define Y3_GPIO_NUM      18
#define Y2_GPIO_NUM       5
#define VSYNC_GPIO_NUM   25
#define HREF_GPIO_NUM    23
#define PCLK_GPIO_NUM    22

// ===== MOTOR PINS =====
#define MOTOR_LEFT_IN1    13
#define MOTOR_LEFT_IN2    12
#define MOTOR_RIGHT_IN1  14
#define MOTOR_RIGHT_IN2  27  

WebServer server(80);

// ===== MOTOR STATE =====
int motorSpeed = 180; 

void initCamera() {
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0       = Y2_GPIO_NUM;
  config.pin_d1       = Y3_GPIO_NUM;
  config.pin_d2       = Y4_GPIO_NUM;
  config.pin_d3       = Y5_GPIO_NUM;
  config.pin_d4       = Y6_GPIO_NUM;
  config.pin_d5       = Y7_GPIO_NUM;
  config.pin_d6       = Y8_GPIO_NUM;
  config.pin_d7       = Y9_GPIO_NUM;
  config.pin_xclk     = XCLK_GPIO_NUM;
  config.pin_pclk     = PCLK_GPIO_NUM;
  config.pin_vsync    = VSYNC_GPIO_NUM;
  config.pin_href     = HREF_GPIO_NUM;
  config.pin_sscb_sda = SIOD_GPIO_NUM;
  config.pin_sscb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn     = PWDN_GPIO_NUM;
  config.pin_reset    = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;

  // Quality/Speed trade-off: use 640x480 for streaming
  if (psramFound()) {
    config.frame_size   = FRAMESIZE_QVGA;  // 320x240
    config.jpeg_quality = 12;
    config.fb_count     = 2;
  } else {
    config.frame_size   = FRAMESIZE_QVGA;
    config.jpeg_quality = 18;
    config.fb_count     = 1;
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("Camera init failed with error 0x%x\n", err);
    return;
  }

  sensor_t *s = esp_camera_sensor_get();
  if (s) {
    s->set_brightness(s,  0);
    s->set_contrast(s,    1);
    s->set_saturation(s,  1);
    s->set_sharpness(s,   1);
    s->set_whitebal(s,    1);
    s->set_awb_gain(s,    1);
    s->set_exposure_ctrl(s, 1);
    s->set_ae_level(s,    0);
    s->set_gain_ctrl(s,   1);
  }
}

void setupMotors() {
  pinMode(MOTOR_LEFT_IN1, OUTPUT);
  pinMode(MOTOR_LEFT_IN2, OUTPUT);
  pinMode(MOTOR_RIGHT_IN1, OUTPUT);
  pinMode(MOTOR_RIGHT_IN2, OUTPUT);

  stopMotors();
}

void stopMotors() {
  digitalWrite(MOTOR_LEFT_IN1, LOW);
  digitalWrite(MOTOR_LEFT_IN2, LOW);
  digitalWrite(MOTOR_RIGHT_IN1, LOW);
  digitalWrite(MOTOR_RIGHT_IN2, LOW);
}

void moveForward() {
  digitalWrite(MOTOR_LEFT_IN1, HIGH);
  digitalWrite(MOTOR_LEFT_IN2, LOW);
  digitalWrite(MOTOR_RIGHT_IN1, HIGH);
  digitalWrite(MOTOR_RIGHT_IN2, LOW);
}

void moveBackward() {
  digitalWrite(MOTOR_LEFT_IN1, LOW);
  digitalWrite(MOTOR_LEFT_IN2, HIGH);
  digitalWrite(MOTOR_RIGHT_IN1, LOW);
  digitalWrite(MOTOR_RIGHT_IN2, HIGH);
}

void turnLeft() {
  digitalWrite(MOTOR_LEFT_IN1, LOW);
  digitalWrite(MOTOR_LEFT_IN2, HIGH);
  digitalWrite(MOTOR_RIGHT_IN1, HIGH);
  digitalWrite(MOTOR_RIGHT_IN2, LOW);
}

void turnRight() {
  digitalWrite(MOTOR_LEFT_IN1, HIGH);
  digitalWrite(MOTOR_LEFT_IN2, LOW);
  digitalWrite(MOTOR_RIGHT_IN1, LOW);
  digitalWrite(MOTOR_RIGHT_IN2, HIGH);
}

// ===== HTTP HANDLERS =====

void handleStream() {
  WiFiClient client = server.client();
  if (!client.connected()) return;

  String boundary = "frame";
  String head = "--" + boundary + "\r\n";
  head += "Content-Type: image/jpeg\r\n";
  head += "Content-Length: %u\r\n\r\n";

  client.println("HTTP/1.1 200 OK");
  client.println("Content-Type: multipart/x-mixed-replace;boundary=--" + boundary);
  client.println("Cache-Control: no-cache");
  client.println();
  client.flush();

  while (client.connected()) {
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
      Serial.println("Camera capture failed");
      delay(10);
      continue;
    }

    client.printf(head.c_str(), fb->len);
    client.write(fb->buf, fb->len);
    client.println("\r\n");
    client.flush();

    esp_camera_fb_return(fb);

    if (!client.connected() || server.hasArg("stop")) break;
  }
}

void handleControl() {
  String cmd = server.arg("cmd");
  cmd.toUpperCase();
  Serial.printf("Control: %s\n", cmd.c_str());

  if (cmd == "F") {
    moveForward();
    server.send(200, "text/plain", "Moving Forward");
  } else if (cmd == "B") {
    moveBackward();
    server.send(200, "text/plain", "Moving Backward");
  } else if (cmd == "L") {
    turnLeft();
    server.send(200, "text/plain", "Turning Left");
  } else if (cmd == "R") {
    turnRight();
    server.send(200, "text/plain", "Turning Right");
  } else if (cmd == "S") {
    stopMotors();
    server.send(200, "text/plain", "Stopped");
  } else {
    server.send(400, "text/plain", "Unknown command. Use F/B/L/R/S");
  }
}

void handleStatus() {
  String json = "{\"status\":\"online\",\"ip\":\"";
  json += WiFi.localIP().toString();
  json += "\",\"rssi\":";
  json += String(WiFi.RSSI());
  json += "}";
  server.send(200, "application/json", json);
}

void handleNotFound() {
  server.send(404, "text/plain", "Not Found");
}

void setup() {
  Serial.begin(115200);
  Serial.println("\n\nESP32-CAM RC Car");

  setupMotors();
  initCamera();

  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  WiFi.setSleep(false);
  Serial.print("Connecting to WiFi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.printf("\nConnected! IP: %s\n", WiFi.localIP().toString().c_str());

  server.on("/stream", HTTP_GET, handleStream);
  server.on("/control", HTTP_GET, handleControl);
  server.on("/status",  HTTP_GET, handleStatus);
  server.onNotFound(handleNotFound);

  server.begin();
  Serial.println("HTTP server started");
  Serial.printf("Stream at: http://%s/stream\n", WiFi.localIP().toString().c_str());
  Serial.printf("Send to:   %s/stream\n", SERVER_HOST);
}

void loop() {
  server.handleClient();
  delay(2);
}

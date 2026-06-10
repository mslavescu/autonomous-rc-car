/*
 ╔═══════════════════════════════════════════════════════════════╗
 ║            ESP32-CAM Autonomous RC Car Firmware               ║
 ║  Hardware : AI Thinker ESP32-CAM  +  L298N Motor Driver       ║
 ║  Features : MJPEG Stream (port 81)  +  HTTP Control (port 80) ║
 ╚═══════════════════════════════════════════════════════════════╝

  WIRING (L298N to ESP32-CAM):
  ┌─────────────────────────────────────┐
  │  L298N       │  ESP32-CAM GPIO      │
  ├─────────────────────────────────────┤
  │  ENA  (PWM)  │  GPIO 14             │
  │  IN1         │  GPIO 13  (L-fwd)    │
  │  IN2         │  GPIO 12  (L-bck)    │
  │  ENB  (PWM)  │  GPIO 15             │
  │  IN3         │  GPIO 16  (R-fwd)    │
  │  IN4         │  GPIO  2  (R-bck)    │
  │  GND         │  GND                 │
  │  5V          │  5V (external power) │
  └─────────────────────────────────────┘

  NOTE: GPIO12 must be LOW at boot (3.3V flash select).
        Motor direction defaults LOW (stopped), so boot is safe.
        GPIO2 has an onboard LED — it will flicker with motor PWM.
        For production, replace GPIO2 with GPIO16 on right motor.

  INSTALL (Arduino IDE):
    Board    : "AI Thinker ESP32-CAM" (esp32 board package)
    Libraries: none extra (all built-in to esp32 board package)
    Upload   : use FTDI with IO0 pulled LOW; remove after flash.
*/

#include "esp_camera.h"
#include <WiFi.h>
#include <WebServer.h>
#include "esp_http_server.h"
#include "esp_timer.h"
#include "img_converters.h"

// ─── WiFi ────────────────────────────────────────────────────
#define WIFI_SSID       "YOUR_WIFI_SSID"
#define WIFI_PASSWORD   "YOUR_WIFI_PASSWORD"

// ─── Server Ports ────────────────────────────────────────────
#define STREAM_PORT   81
#define CONTROL_PORT  80

// ─── Camera Pins: AI Thinker ESP32-CAM ───────────────────────
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

// ─── Motor Driver Pins ────────────────────────────────────────
#define MOTOR_L_ENA   14    // Left  motor PWM   (ENA on L298N)
#define MOTOR_L_IN1   13    // Left  motor forward
#define MOTOR_L_IN2   12    // Left  motor backward
#define MOTOR_R_ENB   15    // Right motor PWM   (ENB on L298N)
#define MOTOR_R_IN3   16    // Right motor forward
#define MOTOR_R_IN4    2    // Right motor backward

// ─── PWM Setup ───────────────────────────────────────────────
#define PWM_FREQ      1000   // Hz
#define PWM_RES          8   // bits  →  0–255
#define PWM_CH_LEFT      0
#define PWM_CH_RIGHT     1

// ─── Speed Presets ───────────────────────────────────────────
#define SPD_STOP     0
#define SPD_SLOW   100
#define SPD_MED    170
#define SPD_FAST   210
#define SPD_MAX    255

// ─── Watchdog: stop motors if no command for N ms ────────────
#define WATCHDOG_MS  2000

// ─── MJPEG boundary string ───────────────────────────────────
#define PART_BOUNDARY "framebound"
static const char* STREAM_CONTENT_TYPE =
  "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char* STREAM_BOUNDARY =
  "\r\n--" PART_BOUNDARY "\r\n";
static const char* STREAM_PART_HDR =
  "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

// ─── Globals ─────────────────────────────────────────────────
httpd_handle_t  stream_httpd = NULL;
WebServer       ctrlServer(CONTROL_PORT);

struct MotorState { int left = 0; int right = 0; };
MotorState  motors;
uint32_t    lastCmdMs = 0;

// ════════════════════════════════════════════════════════════
//  MOTOR FUNCTIONS
// ════════════════════════════════════════════════════════════

void motorsInit() {
  ledcSetup(PWM_CH_LEFT,  PWM_FREQ, PWM_RES);
  ledcSetup(PWM_CH_RIGHT, PWM_FREQ, PWM_RES);
  ledcAttachPin(MOTOR_L_ENA, PWM_CH_LEFT);
  ledcAttachPin(MOTOR_R_ENB, PWM_CH_RIGHT);

  pinMode(MOTOR_L_IN1, OUTPUT);
  pinMode(MOTOR_L_IN2, OUTPUT);
  pinMode(MOTOR_R_IN3, OUTPUT);
  pinMode(MOTOR_R_IN4, OUTPUT);

  motorsSet(0, 0);
  Serial.println("[motors] initialized");
}

void motorsSet(int left, int right) {
  left  = constrain(left,  -SPD_MAX, SPD_MAX);
  right = constrain(right, -SPD_MAX, SPD_MAX);
  motors = {left, right};
  lastCmdMs = millis();

  // — Left motor —
  if (left > 0) {
    digitalWrite(MOTOR_L_IN1, HIGH);
    digitalWrite(MOTOR_L_IN2, LOW);
    ledcWrite(PWM_CH_LEFT, left);
  } else if (left < 0) {
    digitalWrite(MOTOR_L_IN1, LOW);
    digitalWrite(MOTOR_L_IN2, HIGH);
    ledcWrite(PWM_CH_LEFT, -left);
  } else {
    digitalWrite(MOTOR_L_IN1, LOW);
    digitalWrite(MOTOR_L_IN2, LOW);
    ledcWrite(PWM_CH_LEFT, 0);
  }

  // — Right motor —
  if (right > 0) {
    digitalWrite(MOTOR_R_IN3, HIGH);
    digitalWrite(MOTOR_R_IN4, LOW);
    ledcWrite(PWM_CH_RIGHT, right);
  } else if (right < 0) {
    digitalWrite(MOTOR_R_IN3, LOW);
    digitalWrite(MOTOR_R_IN4, HIGH);
    ledcWrite(PWM_CH_RIGHT, -right);
  } else {
    digitalWrite(MOTOR_R_IN3, LOW);
    digitalWrite(MOTOR_R_IN4, LOW);
    ledcWrite(PWM_CH_RIGHT, 0);
  }
}

void motorsStop() { motorsSet(0, 0); }

// ════════════════════════════════════════════════════════════
//  CAMERA INIT
// ════════════════════════════════════════════════════════════

bool cameraInit() {
  camera_config_t cfg;
  cfg.ledc_channel  = LEDC_CHANNEL_0;
  cfg.ledc_timer    = LEDC_TIMER_0;
  cfg.pin_d0        = Y2_GPIO_NUM;
  cfg.pin_d1        = Y3_GPIO_NUM;
  cfg.pin_d2        = Y4_GPIO_NUM;
  cfg.pin_d3        = Y5_GPIO_NUM;
  cfg.pin_d4        = Y6_GPIO_NUM;
  cfg.pin_d5        = Y7_GPIO_NUM;
  cfg.pin_d6        = Y8_GPIO_NUM;
  cfg.pin_d7        = Y9_GPIO_NUM;
  cfg.pin_xclk      = XCLK_GPIO_NUM;
  cfg.pin_pclk      = PCLK_GPIO_NUM;
  cfg.pin_vsync     = VSYNC_GPIO_NUM;
  cfg.pin_href      = HREF_GPIO_NUM;
  cfg.pin_sscb_sda  = SIOD_GPIO_NUM;
  cfg.pin_sscb_scl  = SIOC_GPIO_NUM;
  cfg.pin_pwdn      = PWDN_GPIO_NUM;
  cfg.pin_reset     = RESET_GPIO_NUM;
  cfg.xclk_freq_hz  = 20000000;
  cfg.pixel_format  = PIXFORMAT_JPEG;

  if (psramFound()) {
    cfg.frame_size   = FRAMESIZE_VGA;   // 640 × 480 — more detail for vision
    cfg.jpeg_quality = 10;              // 0 = best, 63 = worst
    cfg.fb_count     = 2;              // double buffer
    Serial.println("[cam] PSRAM found — VGA mode");
  } else {
    cfg.frame_size   = FRAMESIZE_QVGA; // 320 × 240 — fallback
    cfg.jpeg_quality = 12;
    cfg.fb_count     = 1;
    Serial.println("[cam] No PSRAM — QVGA mode");
  }

  esp_err_t err = esp_camera_init(&cfg);
  if (err != ESP_OK) {
    Serial.printf("[cam] FATAL init error: 0x%x\n", err);
    return false;
  }

  // Fine-tune sensor
  sensor_t* s = esp_camera_sensor_get();
  s->set_brightness(s, 0);
  s->set_contrast(s, 1);       // +1 for sharper lane edges
  s->set_saturation(s, 0);
  s->set_whitebal(s, 1);
  s->set_awb_gain(s, 1);
  s->set_exposure_ctrl(s, 1);
  s->set_gain_ctrl(s, 1);
  s->set_lenc(s, 1);
  s->set_raw_gma(s, 1);
  s->set_hmirror(s, 0);        // flip if camera is mounted upside-down
  s->set_vflip(s, 0);

  Serial.println("[cam] initialized");
  return true;
}

// ════════════════════════════════════════════════════════════
//  MJPEG STREAM SERVER  (port 81, path /stream)
// ════════════════════════════════════════════════════════════

static esp_err_t streamHandler(httpd_req_t* req) {
  camera_fb_t* fb     = NULL;
  uint8_t*     jpgBuf = NULL;
  size_t       jpgLen = 0;
  char         partHdr[64];
  esp_err_t    res    = ESP_OK;

  res = httpd_resp_set_type(req, STREAM_CONTENT_TYPE);
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");

  while (true) {
    fb = esp_camera_fb_get();
    if (!fb) { res = ESP_FAIL; break; }

    if (fb->format != PIXFORMAT_JPEG) {
      bool ok = frame2jpg(fb, 80, &jpgBuf, &jpgLen);
      esp_camera_fb_return(fb);
      fb = NULL;
      if (!ok) { res = ESP_FAIL; break; }
    } else {
      jpgBuf = fb->buf;
      jpgLen = fb->len;
    }

    // Send multipart boundary
    if (res == ESP_OK)
      res = httpd_resp_send_chunk(req, STREAM_BOUNDARY, strlen(STREAM_BOUNDARY));

    // Send part header (content-type + length)
    if (res == ESP_OK) {
      size_t hLen = snprintf(partHdr, sizeof(partHdr), STREAM_PART_HDR, jpgLen);
      res = httpd_resp_send_chunk(req, partHdr, hLen);
    }

    // Send JPEG data
    if (res == ESP_OK)
      res = httpd_resp_send_chunk(req, (const char*)jpgBuf, jpgLen);

    // Cleanup
    if (fb) { esp_camera_fb_return(fb); fb = NULL; jpgBuf = NULL; }
    else if (jpgBuf) { free(jpgBuf); jpgBuf = NULL; }

    if (res != ESP_OK) break;
  }
  return res;
}

void streamServerStart() {
  httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
  cfg.server_port = STREAM_PORT;
  cfg.ctrl_port   = 32768;               // must differ from control server
  cfg.max_uri_handlers = 2;

  httpd_uri_t streamUri = {
    .uri      = "/stream",
    .method   = HTTP_GET,
    .handler  = streamHandler,
    .user_ctx = NULL
  };

  if (httpd_start(&stream_httpd, &cfg) == ESP_OK) {
    httpd_register_uri_handler(stream_httpd, &streamUri);
    Serial.printf("[stream] http://%s:%d/stream\n",
                  WiFi.localIP().toString().c_str(), STREAM_PORT);
  } else {
    Serial.println("[stream] FATAL: failed to start");
  }
}

// ════════════════════════════════════════════════════════════
//  CONTROL SERVER  (port 80)
// ════════════════════════════════════════════════════════════

void handleRoot() {
  String ip = WiFi.localIP().toString();
  String html = "<!DOCTYPE html><html><head><title>ESP32-CAM Car</title>"
    "<style>body{font-family:monospace;background:#111;color:#0f0;padding:20px}"
    "a{color:#0ff}</style></head><body>"
    "<h2>ESP32-CAM RC Car</h2>"
    "<p>Stream&nbsp;: <a href='http://" + ip + ":81/stream'>http://" + ip + ":81/stream</a></p>"
    "<p>Status&nbsp;: <a href='/status'>/status</a></p>"
    "<hr><p><b>Control API:</b></p>"
    "<p>GET /control?left=&lt;-255..255&gt;&amp;right=&lt;-255..255&gt;</p>"
    "<p>GET /control?cmd=forward|backward|left|right|stop|spin_left|spin_right</p>"
    "</body></html>";
  ctrlServer.sendHeader("Access-Control-Allow-Origin", "*");
  ctrlServer.send(200, "text/html", html);
}

void handleControl() {
  int  left = 0, right = 0;

  if (ctrlServer.hasArg("cmd")) {
    String cmd = ctrlServer.arg("cmd");
    if      (cmd == "forward")    { left =  SPD_MED;  right =  SPD_MED;  }
    else if (cmd == "backward")   { left = -SPD_MED;  right = -SPD_MED;  }
    else if (cmd == "left")       { left = -SPD_SLOW; right =  SPD_MED;  }
    else if (cmd == "right")      { left =  SPD_MED;  right = -SPD_SLOW; }
    else if (cmd == "stop")       { left =  0;        right =  0;        }
    else if (cmd == "spin_left")  { left = -SPD_MED;  right =  SPD_MED;  }
    else if (cmd == "spin_right") { left =  SPD_MED;  right = -SPD_MED;  }
    else if (cmd == "fast_fwd")   { left =  SPD_FAST; right =  SPD_FAST; }
  } else {
    if (ctrlServer.hasArg("left"))
      left  = ctrlServer.arg("left").toInt();
    if (ctrlServer.hasArg("right"))
      right = ctrlServer.arg("right").toInt();
  }

  motorsSet(left, right);

  String json = "{\"ok\":true,\"left\":" + String(left) +
                ",\"right\":" + String(right) + "}";
  ctrlServer.sendHeader("Access-Control-Allow-Origin", "*");
  ctrlServer.send(200, "application/json", json);
}

void handleStatus() {
  String json =
    "{\"ip\":\"" + WiFi.localIP().toString() + "\""
    ",\"rssi\":"  + String(WiFi.RSSI()) +
    ",\"left\":"  + String(motors.left) +
    ",\"right\":" + String(motors.right) +
    ",\"heap\":"  + String(ESP.getFreeHeap()) +
    ",\"uptime\":" + String(millis()) +
    "}";
  ctrlServer.sendHeader("Access-Control-Allow-Origin", "*");
  ctrlServer.send(200, "application/json", json);
}

void ctrlServerStart() {
  ctrlServer.on("/",        handleRoot);
  ctrlServer.on("/control", handleControl);
  ctrlServer.on("/status",  handleStatus);
  ctrlServer.begin();
  Serial.printf("[ctrl]   http://%s:%d/control\n",
                WiFi.localIP().toString().c_str(), CONTROL_PORT);
}

// ════════════════════════════════════════════════════════════
//  SETUP
// ════════════════════════════════════════════════════════════

void setup() {
  Serial.begin(115200);
  Serial.println("\n╔═══════════════════════════════╗");
  Serial.println(  "║   ESP32-CAM RC Car Booting    ║");
  Serial.println(  "╚═══════════════════════════════╝");

  motorsInit();

  if (!cameraInit()) {
    Serial.println("[FATAL] Camera init failed. Halting.");
    while (true) delay(1000);
  }

  // Connect WiFi
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("[wifi] Connecting");
  for (int i = 0; WiFi.status() != WL_CONNECTED && i < 40; i++) {
    delay(500); Serial.print(".");
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("\n[wifi] Connected! IP: " + WiFi.localIP().toString());
  } else {
    Serial.println("\n[wifi] FAILED — starting hotspot");
    WiFi.softAP("ESP32-Car", "carcar123");
    Serial.println("[wifi] AP: ESP32-Car  pass: carcar123");
    Serial.println("[wifi] AP IP: " + WiFi.softAPIP().toString());
  }

  streamServerStart();
  ctrlServerStart();

  Serial.println("\n[ready] All systems go.");
}

// ════════════════════════════════════════════════════════════
//  LOOP
// ════════════════════════════════════════════════════════════

uint32_t lastWifiCheck = 0;

void loop() {
  ctrlServer.handleClient();

  uint32_t now = millis();

  // WiFi reconnect watchdog
  if (now - lastWifiCheck > 5000) {
    lastWifiCheck = now;
    if (WiFi.getMode() == WIFI_STA && WiFi.status() != WL_CONNECTED) {
      Serial.println("[wifi] Lost — reconnecting...");
      WiFi.reconnect();
    }
  }

  // Safety watchdog: no command received → stop
  if (now - lastCmdMs > WATCHDOG_MS && (motors.left != 0 || motors.right != 0)) {
    Serial.println("[safety] Watchdog timeout — stopping motors");
    motorsStop();
  }

  delay(5);
}

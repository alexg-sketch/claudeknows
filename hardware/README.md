# Robot wiring (LaundryBotProto)

Two wiring sheets made with [WireViz](https://github.com/wireviz/WireViz). Open the `.html` files in a
browser: each shows the diagram and a parts list (BOM). The `.yml` files are the source; edit them and
re-render with `pip install wireviz` (needs Graphviz) and `wireviz power.yml signals.yml`.

| Sheet | What's on it |
| --- | --- |
| `power.yml` / `power.html` | Battery, fuse, battery monitor, switch, charging contacts, 5 V supply for the Pi, motor power |
| `signals.yml` / `signals.html` | Pi GPIO header, camera, motor driver logic, wheel encoders, bumpers, cliff sensors |

## Parts and why

| Part | Pick | Why |
| --- | --- | --- |
| Brain | Raspberry Pi 5 (owned) | Films, uploads, live recognition |
| Camera | Pi Camera Module 3 **Wide** + Pi 5 ribbon (22 to 15 pin, 200 mm) | Wide lens sees more of a room per photo |
| Battery | 3S Li-ion 18650 pack with BMS, 11.1 V, 2500 mAh or more, XT60 | Matches 12 V motors; BMS protects the cells |
| Fuse | Inline blade fuse, 7.5 A | Stops a short from becoming a fire |
| Switch | Rocker, 10 A 12 V DC | One off switch for everything |
| Pi supply | Buck converter 5.1 V 5 A | Pi 5 wants 5 A; set it to 5.1 V before plugging in |
| Motors | 2x JGA25-370 12 V gear motor with Hall encoder, 150-200 rpm | Cheap, common, encoders measure how far each wheel turned |
| Motor driver | TB6612FNG module | Runs both motors, 3.3 V logic (Pi safe), small |
| Battery monitor | INA226 module (R010 shunt) | Battery % and "am I charging?" so the Pi knows when to upload |
| Charging | 2 spring contacts or copper pads + SB560 Schottky diode; dock uses a 3S (12.6 V) CC/CV charger, 2 A | Robot drives onto the dock to charge; the diode keeps the contacts dead when off the dock |
| Wiring helpers | 2 WAGO lever connectors, a perfboard or Pi proto HAT for the 3.3 V/GND strip | Fewer splices |
| Distance | HC-SR04 ultrasonic sensor (front) + 1 kOhm and 2 kOhm resistors | Sees walls and furniture before bumping into them; resistors drop its 5 V ECHO signal to Pi-safe 3.3 V |
| Optional | 2 microswitch bumpers, 2 TCRT5000 cliff sensors | Know when it hits a wall or reaches stairs |

Wire: 18 AWG for battery and motor power, 22-24 AWG (or Dupont jumpers) for signals.

## Pi GPIO pins used (BCM numbers)

| Pin | GPIO | Goes to |
| --- | --- | --- |
| 1 | 3V3 | 3.3 V strip |
| 6 | GND | GND strip |
| 3 / 5 | GPIO2 / GPIO3 | INA226 SDA / SCL (I2C) |
| 32 / 29 / 31 | GPIO12 / 5 / 6 | Driver PWMA / AIN1 / AIN2 (left motor) |
| 33 / 38 / 40 | GPIO13 / 20 / 21 | Driver PWMB / BIN1 / BIN2 (right motor) |
| 37 | GPIO26 | Driver STBY (high = motors enabled) |
| 11 / 13 | GPIO17 / 27 | Left encoder A / B |
| 15 / 16 | GPIO22 / 23 | Right encoder A / B |
| 18 / 22 | GPIO24 / 25 | Left / right bumper |
| 7 / 36 | GPIO4 / 16 | Left / right cliff sensor |
| 2 | 5V | Ultrasonic sensor VCC |
| 12 | GPIO18 | Ultrasonic TRIG |
| 35 | GPIO19 | Ultrasonic ECHO (through the 1k/2k divider) |

## Things to know

- **Pi power:** a plain 5 V converter can't tell the Pi 5 it gives 5 A, so add `usb_max_current_enable=1`
  to `/boot/firmware/config.txt`. Otherwise the Pi limits its USB ports.
- **Charging contacts:** the diode costs about 0.4 V, so the pack charges to roughly 85-90%. That's
  gentler on the cells. Charging works with the switch off.
- **Encoders run on 3.3 V**, never 5 V, so their signals are safe for the Pi.
- **Motor driver limit:** TB6612FNG is 1.2 A per motor. If it gets hot or the robot is heavy, swap in a
  bigger driver (for example a DRV8871 per motor); the GPIO pins can stay the same.
- **Wheel spins the wrong way:** swap that motor's two power wires.
- **Ultrasonic ECHO is 5 V:** it must go through the divider (1 kOhm from ECHO to the Pi pin, 2 kOhm from
  the Pi pin to GND). The 3.3 V versions (HC-SR04P, RCWL-1601) can skip it and use 3V3 instead of 5V.
- **Never** connect 5 V or the battery to a GPIO pin.

import serial
import time

ser = serial.Serial()
ser.port = "/dev/ttyUSB0"
ser.baudrate = 128000
ser.timeout = 1
ser.dtr = False
ser.rts = False

try:
    ser.open()

    print("STEP 1: DTR=False, RTS=False")
    time.sleep(5)

    print("STEP 2: DTR=True, RTS=False")
    ser.dtr = True
    time.sleep(5)

    print("STEP 3: DTR=False, RTS=False")
    ser.dtr = False
    time.sleep(5)

finally:
    print("STEP 4: Closing serial port")
    ser.close()
    time.sleep(5)
    print("TEST COMPLETE")

#!/usr/bin/env python3
"""Run the preserved RH56H1 gateway on the identified left-hand adapter."""

from pathlib import Path

import rh56h1_gateway_v2 as gateway


LEFT_HAND_PORT = Path(
    "/dev/serial/by-id/usb-FTDI_FT232R_USB_UART_BG00RE8B-if00-port0"
)


def main() -> None:
    if not LEFT_HAND_PORT.exists():
        raise SystemExit(
            f"Left-hand RS485 adapter not found: {LEFT_HAND_PORT}. "
            "Check the USB connection before starting the gateway."
        )
    gateway.SERIAL_PORT = str(LEFT_HAND_PORT)
    gateway.main()


if __name__ == "__main__":
    main()

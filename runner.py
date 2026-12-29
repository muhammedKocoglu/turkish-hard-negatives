"""Process-local CUDA waiting policy and temperature pacing for the laptop."""
import ctypes
import sys
import time
from pathlib import Path

import experiment


def blocking_wait():
    driver = ctypes.CDLL('libcuda.so.1')
    if driver.cuInit(0) != 0:
        raise SystemExit('CUDA erişilemiyor.')
    # CU_CTX_SCHED_BLOCKING_SYNC lets the host sleep during device synchronization.
    rc = driver.cuDevicePrimaryCtxSetFlags_v2(0, 4)
    if rc:
        raise SystemExit(f'CUDA bekleme ayarı yapılamadı ({rc}).')


def install_pacing():
    sensor = next((p/'temp' for p in Path('/sys/class/thermal').glob('thermal_zone*')
                   if (p/'type').read_text().strip() == 'x86_pkg_temp'), None)
    if sensor is None:
        raise SystemExit('İşlemci sıcaklık sensörü bulunamadı.')
    check = experiment.boundary
    last = 0.

    def paced():
        nonlocal last
        check()
        if time.monotonic()-last < 0.5:
            return
        temp = int(sensor.read_text())
        if temp >= 90000:
            print(f'Soğuma arası ({temp/1000:.0f} °C)',flush=True)
            while int(sensor.read_text()) > 80000:
                check()
                time.sleep(2)
        last = time.monotonic()

    experiment.boundary = paced


if __name__ == '__main__':
    if sys.argv[1:] in (['pilot'],['devam']):
        blocking_wait()
        install_pacing()
    experiment.main()

"""OPTIONAL real-browser check (needs: pip install selenium, plus Firefox + geckodriver on PATH or set FIREFOX_BIN/GECKODRIVER).
Opens each Deepchecks report from file:// in headless Firefox and confirms the charts are drawn."""
import os, sys, time, glob, shutil
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
o = Options(); o.add_argument('-headless')
if os.environ.get('FIREFOX_BIN'): o.binary_location = os.environ['FIREFOX_BIN']
d = webdriver.Firefox(options=o, service=Service(os.environ.get('GECKODRIVER') or shutil.which('geckodriver'))); d.set_window_size(1300, 2400)
JS = "return {plotly: typeof window.Plotly, graphs: document.querySelectorAll('.plotly-graph-div').length, drawn: document.querySelectorAll('.plotly-graph-div .svg-container').length, text: document.body.innerText.length}"
ok = True
try:
    for f in sorted(glob.glob('outputs/deepchecks/deepchecks_*.html')):
        d.get('file://' + os.path.abspath(f)); time.sleep(5); r = d.execute_script(JS)
        good = r['plotly'] == 'object' and r['graphs'] >= 13 and r['drawn'] == r['graphs'] and r['text'] > 2000; ok &= good
        print(('PASS' if good else 'FAIL'), os.path.basename(f), r)
    d.get('file://' + os.path.abspath('outputs/deepchecks_report.html')); time.sleep(8)
    frames = d.find_elements(By.TAG_NAME, 'iframe'); tot = 0
    for i, fr in enumerate(frames):
        d.switch_to.frame(fr); time.sleep(3); r = d.execute_script(JS); d.switch_to.default_content(); tot += r['drawn']
        good = r['graphs'] >= 13 and r['drawn'] == r['graphs']; ok &= good; print(('PASS' if good else 'FAIL'), f'deepchecks_report.html iframe {i+1}', r)
    ok &= len(frames) == 3
finally: d.quit()
print('ALL RENDER CHECKS PASSED' if ok else 'RENDER CHECK FAILED'); sys.exit(0 if ok else 1)

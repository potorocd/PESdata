# -*- coding: utf-8 -*-
"""
Created on Thu Jul 7 18:51:36 2022

author: Dr. Dmitrii Potorochin
email:  dmitrii.potorochin@desy.de
        dmitrii.potorochin@physik.tu-freiberg.de
        dm.potorochin@gmail.com
"""
# Switching off internal Kivy logger to exclude spamming
import os
import re
import copy
os.environ["KIVY_NO_CONSOLELOG"] = "1"
# Configs must be set up before loading the app
from kivy.config import Config
Config.set('kivy', 'log_enable', 0)
Config.set('graphics', 'resizable', True)
Config.set('graphics', 'fullscreen', 'False')
Config.set('graphics', 'window_state', 'maximized')
Config.write()
from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.label import Label
from kivy.uix.button import Button
from kivy.uix.togglebutton import ToggleButton
from kivy.uix.textinput import TextInput
from kivy.uix.popup import Popup
from kivy.uix.scrollview import ScrollView
from kivy.uix.gridlayout import GridLayout
from kivy.uix.spinner import Spinner, SpinnerOption
from kivy.uix.relativelayout import RelativeLayout
from kivy.uix.widget import Widget
from kivy.uix.image import Image
from kivy.uix.checkbox import CheckBox
from kivy.core.clipboard import Clipboard
from kivy.core.window import Window
from kivy.core.image import Image as CoreImage
from kivy.graphics import Color, Rectangle, Triangle, Line, Ellipse
from kivy.core.text import Label as CoreLabel
from kivy.clock import Clock
from kivy.base import ExceptionHandler, ExceptionManager
from kivy.utils import get_color_from_hex
from weakref import WeakKeyDictionary
import threading
from importlib.util import find_spec
from time import monotonic
import json
from functools import partial
import numpy as np
from IPython import get_ipython
import calendar
from time import gmtime
from datetime import datetime
from types import SimpleNamespace
import matplotlib.pyplot as plt
from sys import exc_info
import sys
from traceback import extract_tb, format_exception

dir_path = os.path.dirname(os.path.realpath(__file__))
os.chdir(dir_path)
from packages.PESdata_OOP import map_cut
from packages.PESdata_OOP import plot_files
from packages.PESdata_OOP import slice_dragger
from packages.PESdata_OOP import tof_energy, fit_tof_calibration
from packages.PESdata_OOP import read_bias, read_tof_positions
from packages.PESdata_OOP import read_tof_profile, fit_voigt_peak
from packages import updater

# Loading configs from json file.
try:
    with open('config.json', 'r') as json_file:
        config = json.load(json_file)
except FileNotFoundError:
    with open('packages/config.json', 'r') as json_file:
        config = json.load(json_file)
config = json.dumps(config)
config = json.loads(config,
                    object_hook=lambda d: SimpleNamespace(**d))

# Loading the active module
if config.file_type == 'CasaXPS':
    try:
        from packages.PESdata_OOP import create_batch_CasaXPS as create_batch
    except:
        from packages.PESdata_OOP import create_batch_WESPE as create_batch
elif config.file_type == 'ibw':
    try:
        from packages.PESdata_OOP import create_batch_ibw as create_batch
    except:
        from packages.PESdata_OOP import create_batch_WESPE as create_batch
elif config.file_type == 'ALS':
    from packages.PESdata_OOP import create_batch_ALS as create_batch
elif config.file_type == 'MM':
    from packages.PESdata_OOP import create_batch_MM as create_batch
else:
    from packages.PESdata_OOP import create_batch_WESPE as create_batch

# Dictionary for colors
color_dict = {
  0: 'blue',
  1: 'tab:red',
  2: 'black',
  3: 'tab:orange',
  4: 'tab:green',
  5: 'deeppink',
  6: 'tab:cyan',
  7: 'magenta',
  8: 'yellow'
}


def scan_dir(file_dir):
    '''
    This function determines what module must be loaded for the input data.

    '''
    dir_dict = {}
    count_dict = {}
    for k in ['.ibw', '.txt', '.h5', '.mat', '.4q', '.1q', '.hextof',
              '.sxp', '.parquet']:
        dir_dump = []
        counter = 0
        for i in os.walk(file_dir):
            for j in i[2]:
                if k in j.lower():
                    dir_dump.append(i[0])
                    counter += 1
        dir_dict[k] = dir_dump
        count_dict[k] = counter
    if len(dir_dict['.mat']) > 0:
        file_type = 'WESPE'
    elif len(dir_dict['.4q']) > 0:
        file_type = 'WESPE'
    elif len(dir_dict['.1q']) > 0:
        file_type = 'WESPE'
    elif len(dir_dict['.hextof']) > 0 or len(dir_dict['.sxp']) > 0 or len(dir_dict['.parquet']) > 0:
        file_type = 'MM'
    else:
        if len(dir_dict['.h5']) > 0:
            file_type = 'ALS'
        else:
            if len(dir_dict['.ibw']) > 0:
                file_type = 'ibw'
            else:
                if len(dir_dict['.txt']) > 0:
                    file_type = 'CasaXPS'
                else:
                    file_type = 'UNKNOWN'
    return file_type


FONT_REF_SIZE = (1920, 1080)
FONT_SCALE_LIMITS = (0.5, 2.0)
_font_sizes = WeakKeyDictionary()
_qt_app = None


def font_scale():
    scale = min(Window.width / FONT_REF_SIZE[0],
                Window.height / FONT_REF_SIZE[1])
    return max(FONT_SCALE_LIMITS[0], min(FONT_SCALE_LIMITS[1], scale))


def center_text_input(widget, *args):
    pad_y = max(0, (widget.height - widget.line_height) / 2)
    pad_right = widget.height if hasattr(widget, 'icon_rect') else 6
    widget.padding = [6, pad_y, pad_right, pad_y]


def add_field_icon(field, icon, callback):
    with field.canvas.after:
        color = Color(1, 1, 1, 1)
        rect = Rectangle(texture=CoreImage(icon).texture)
    field.icon_rect = rect

    def place(*args):
        size = field.height * 0.6
        rect.size = (size, size)
        rect.pos = (field.right - size - (field.height - size) / 2,
                    field.y + (field.height - size) / 2)

    pending = []

    def release(dt):
        color.rgba = (1, 1, 1, 1)
        pending.clear()
        callback()

    def touch_down(widget, touch):
        x, y = rect.pos
        w, h = rect.size
        if not (x - 4 <= touch.x <= x + w + 4 and
                y - 4 <= touch.y <= y + h + 4):
            return
        if getattr(touch, 'button', 'left') != 'left':
            return
        if not pending and not touch.is_double_tap:
            pending.append(True)
            color.rgba = (0.5, 0.5, 0.5, 1)
            Clock.schedule_once(release, 0.1)
        return True

    field.bind(pos=place, size=place, on_touch_down=touch_down)
    place()
    center_text_input(field)


def process_qt_events(*args):
    if 'matplotlib.backends.qt_compat' not in sys.modules:
        return
    from matplotlib.backends.qt_compat import QtWidgets
    qt_app = QtWidgets.QApplication.instance()
    if qt_app is None:
        return
    qt_app.processEvents()
    for window in qt_app.topLevelWidgets():
        if not (isinstance(window, QtWidgets.QMainWindow) and window.isVisible()):
            continue
        state = window.property('pesdata_raise')
        if state is None:
            window.setProperty('pesdata_raise', 1)
            title = window.windowTitle()
            window.setWindowTitle(title + ' ')
            window.setWindowTitle(title)
        elif state == 1:
            window.setProperty('pesdata_raise', 2)
            window.raise_()
            window.activateWindow()


class JobCancelled(Exception):
    pass


def report_error(text, err):
    print(text)
    print('Error message:')
    print(err)
    print('Traceback:')
    print(extract_tb(err.__traceback__))
    details = ''.join(format_exception(type(err), err, err.__traceback__))
    message = f'{type(err).__name__}: {err}' if str(err) else type(err).__name__
    Clock.schedule_once(lambda dt: show_error(text, message, details))


_open_errors = set()


def show_error(text, message, details):
    key = (text, message)
    if key in _open_errors:
        return
    _open_errors.add(key)
    size = config.kivy_font_size

    def label(value, color=config.kivy_color_white, font=size, bold=False):
        widget = Label(text=value, color=color, bold=bold,
                       font_name=config.kivy_font, font_size=font,
                       halign='left', valign='top', size_hint_y=None)
        widget.bind(width=lambda w, width: setattr(w, 'text_size',
                                                   (width, None)),
                    texture_size=lambda w, value: setattr(w, 'height',
                                                          value[1]))
        return widget

    def button(value, width):
        return Button(text=value, bold=True,
                      background_color=config.kivy_color_button,
                      font_name=config.kivy_font,
                      font_size=config.kivy_font_size_title,
                      color=config.kivy_color_white, size_hint=(width, 1))

    body = GridLayout(cols=1, spacing=14, size_hint_y=None, padding=(4, 4))
    body.bind(minimum_height=body.setter('height'))
    body.add_widget(label(text, config.kivy_color_title,
                          config.kivy_font_size_title, True))
    body.add_widget(label(message, (1, 0.65, 0.25, 1)))
    trace = label(details, (0.75, 0.75, 0.75, 1), size*0.8)
    scroll = ScrollView(bar_width=10, bar_color=(0, 1, 0.81, 0.9),
                        bar_inactive_color=(0, 1, 0.81, 0.5),
                        scroll_type=['bars', 'content'])
    scroll.add_widget(body)
    content = BoxLayout(orientation='vertical', padding=18, spacing=12)
    content.add_widget(scroll)
    row = BoxLayout(spacing=12, size_hint_y=None,
                    height=config.kivy_font_size_title*font_scale()*2.2)
    close = button('Close', 0.5)
    more = button('Details', 0.25)
    copy = button('Copy', 0.25)
    row.add_widget(close)
    row.add_widget(more)
    row.add_widget(copy)
    content.add_widget(row)
    popup = Popup(title='Something went wrong', content=content,
                  size_hint=(0.6, 0.5), title_font=config.kivy_font,
                  title_size=config.kivy_font_size_title)

    def toggle(instance):
        if trace.parent is None:
            body.add_widget(trace)
            more.text = 'Hide'
            popup.size_hint = (0.8, 0.8)
        else:
            body.remove_widget(trace)
            more.text = 'Details'
            popup.size_hint = (0.6, 0.5)

    def copy_text(instance):
        Clipboard.copy(f'{text}\n{message}\n\n{details}')
        copy.text = 'Copied'
        Clock.schedule_once(lambda dt: setattr(copy, 'text', 'Copy'), 2)

    more.bind(on_press=toggle)
    copy.bind(on_press=copy_text)
    close.bind(on_press=popup.dismiss)
    popup.bind(on_dismiss=lambda *args: _open_errors.discard(key))
    popup.open()


class ErrorHandler(ExceptionHandler):
    def handle_exception(self, inst):
        if isinstance(inst, (KeyboardInterrupt, SystemExit)):
            return ExceptionManager.RAISE
        try:
            report_error('Unexpected error. PESdata keeps running, '
                         'but the last action may not have finished.', inst)
        except Exception:
            return ExceptionManager.RAISE
        return ExceptionManager.PASS


def run_sort_key(name):
    return (0, int(name), name) if name.isdigit() else (1, 0, name.lower())


def path_size(entry):
    try:
        if not entry.is_dir(follow_symlinks=False):
            return entry.stat().st_size
        total = 0
        for root, dirs, files in os.walk(entry.path):
            for f in files:
                try:
                    total += os.path.getsize(os.path.join(root, f))
                except OSError:
                    pass
        return total
    except OSError:
        return 0


def format_size(size):
    for unit in ('B', 'KB', 'MB', 'GB', 'TB'):
        if size < 1000 or unit == 'TB':
            break
        size /= 1024
    return f'{size:.1f} {unit}' if size < 10 and unit != 'B' else f'{size:.0f} {unit}'


def list_runs(folder):
    skip = {'', 'fig_output', 'netCDF_maps', 'ASCII_output', 'Igor_output', 'TIFF_output'}
    sizes = {}
    for entry in os.scandir(folder):
        name = entry.name.split('.')[0]
        if entry.name.startswith('.') or name in skip:
            continue
        sizes[name] = sizes.get(name, 0) + path_size(entry)
    return sorted(sizes, key=run_sort_key), sizes


def update_font_sizes(*args):
    scale = font_scale()
    for top in Window.children:
        for widget in top.walk(restrict=True):
            if not hasattr(widget, 'font_size'):
                continue
            current = widget.font_size
            base, applied = _font_sizes.get(widget, (None, None))
            if base is None and isinstance(widget, TextInput):
                widget.bind(height=center_text_input,
                            line_height=center_text_input)
                center_text_input(widget)
            if base is None or current != applied:
                base = current
            new = base * scale
            if new != current:
                widget.font_size = new
            _font_sizes[widget] = (base, new)


NO_DATA = '[color=888888]no data[/color]'
WARN = '[color=ffa640]{}[/color]'


def run_name(run):
    name = str(run.run_num)
    if getattr(run, 'static_marker', False) and not name.endswith('s'):
        name += 's'
    return name


def plain_text(text):
    return re.sub(r'\[/?[a-z][^\]]*\]', '', str(text))


def current_file_type():
    try:
        return read_config().get('file_type', config.file_type)
    except (OSError, ValueError):
        return config.file_type


def data_preview(run):
    head = getattr(run, 'data_head', None)
    if head is None or not hasattr(head, 'columns') or len(head) == 0:
        return None

    def text(value):
        if isinstance(value, (float, np.floating)):
            return f'{value:.6g}' if np.isfinite(value) else NO_DATA
        return str(value)

    titles = [str(head.index.name or '#')] + [str(c) for c in head.columns]
    rows = [[str(index)] + [text(v) for v in values]
            for index, values in zip(head.index, head.itertuples(index=False))]
    return titles, rows


def run_details(run):
    if not hasattr(run, 'e_num'):
        return None

    def missing(attr):
        value = getattr(run, attr, None)
        return value is None or np.ndim(value) == 0

    def number(attr, digits=2, unit='', check=None):
        if check is not None and missing(check):
            return NO_DATA
        try:
            value = float(getattr(run, attr))
        except (TypeError, ValueError, AttributeError):
            return NO_DATA
        if not np.isfinite(value):
            return NO_DATA
        return f'{value:.{digits}f}{unit}'

    static = bool(run.is_static)
    mm = current_file_type() == 'MM'
    tag = getattr(run, 'delay_tag', '')
    corrections = {'': 'none', '_bam': '-BAM', '_pbam': '+BAM',
                   '_lam': '-LAM', '_plam': '+LAM'}
    correction = corrections.get(tag.replace('_neg', ''), tag)
    if tag.endswith('_neg'):
        correction += ', sign -'
    full = str(run.file_full)
    file_name = re.split(r'[\\/]', full)[-1]
    folder = full[:len(full) - len(file_name)].rstrip('\\/')
    general = [('File', file_name),
               ('Folder', folder or NO_DATA),
               ('Type', 'Static' if static else 'Delay scan'),
               ('Electrons', f'{int(run.e_num):,}')]
    if not mm:
        general.append(('Detector', str(getattr(run, 'DLD', ''))))
    columns = getattr(run, 'columns_used', None)
    if isinstance(columns, dict):
        columns = [(str(key), str(value)) for key, value in columns.items()
                   if value is not None]
    elif columns:
        columns = [('Columns', str(columns))]
    energy_unit = '' if mm else ' eV'
    energy = []
    if np.ndim(getattr(run, 'KE', [])) == 0:
        energy += [('Kinetic energy (KE)', f'{run.KE:g} eV'),
                   ('Pass energy (PE)', f'{run.PE:g} eV')]
    digits = 3 if mm else 2
    energy += [('Min ' + ('TOF' if mm else 'KE'),
                number('KE_min', digits, energy_unit)),
               ('Max ' + ('TOF' if mm else 'KE'),
                number('KE_max', digits, energy_unit)),
               ('Mean ' + ('TOF' if mm else 'KE'),
                number('KE_mean', digits, energy_unit))]
    if hasattr(run, 'BE_min'):
        energy += [('Min BE', number('BE_min', 2, ' eV', 'mono')),
                   ('Max BE', number('BE_max', 2, ' eV', 'mono')),
                   ('Mean BE', number('BE_mean', 2, ' eV', 'mono'))]
    energy.append(('FEL mono', number('mono_mean', 2, ' eV', 'mono')))
    if static:
        delay = [('Delay', 'static run (no delay scan)')]
        if getattr(run, 'static', None) is not None:
            delay.append(('Assigned value', str(run.static)))
    else:
        delay = [('Min delay', number('delay_min', 2, ' ps')),
                 ('Max delay', number('delay_max', 2, ' ps')),
                 ('Mean delay', number('delay_mean', 2, ' ps')),
                 ('Correction', correction)]
    bunches = [('MacroBunches', f'{int(run.B_num):,}'),
               ('MicroBunches', str(run.MB_num)
                if np.ndim(run.MB_num) == 0 else NO_DATA)]
    intensity = [('Min GMD', number('GMD_min', 2, check='GMD')),
                 ('Max GMD', number('GMD_max', 2, check='GMD')),
                 ('Mean GMD', number('GMD_mean', 2, check='GMD'))]
    if missing('diode'):
        intensity.append(('Mean diode', NO_DATA))
    else:
        value = float(np.nanmean(run.diode))
        intensity.append(('Mean diode', f'{value:.3g}'
                          if np.isfinite(value) else NO_DATA))
    sections = [('General', general), ('Energy', energy), ('Delay', delay),
                ('Bunches', bunches), ('Intensity', intensity)]
    if columns:
        sections.append(('Data columns', columns))
    return sections


def run_table(batch, elapsed):
    runs = list(getattr(batch, 'batch_list', []))
    file_type = current_file_type()
    if file_type not in ('WESPE', 'MM') or not runs:
        return None
    names = [run_name(run) for run in runs]

    def missing(run, attr):
        value = getattr(run, attr, None)
        return value is None or np.ndim(value) == 0

    def number(value, digits=2):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        return None if not np.isfinite(value) else f'{value:.{digits}f}'

    def span(low, high, digits=2, unit=''):
        low, high = number(low, digits), number(high, digits)
        if low is None or high is None:
            return NO_DATA
        return f'{low} \u2026 {high}{unit}'

    static = [bool(run.is_static) for run in runs]
    mixed = any(static) and not all(static)
    checks = []
    if mixed:
        listed = [n for n, s in zip(names, static) if s == (sum(static) <=
                                                               len(runs)/2)]
        checks.append((False, 'Static and delay scans mixed ('
                       + ', '.join(listed) + ')'))
    elif len(runs) > 1:
        checks.append((True, 'All runs are static' if all(static)
                       else 'All runs are delay scans'))
    flagged_ke = set()
    ke = [run.KE for run in runs]
    if all(np.ndim(k) == 0 for k in ke) and len(runs) > 1:
        median = np.median(ke)
        if np.max(ke) - np.min(ke) > 5:
            flagged_ke = {i for i, k in enumerate(ke) if abs(k - median) > 2.5}
            checks.append((False, 'Different energy regions ('
                           + ', '.join(names[i] for i in sorted(flagged_ke))
                           + ')'))
        else:
            checks.append((True, 'Same energy region'))
    flagged_mono = set()
    mono = [None if missing(run, 'mono') else float(run.mono_mean)
            for run in runs]
    known = [m for m in mono if m is not None and np.isfinite(m)]
    if len(known) > 1:
        median = np.median(known)
        if max(known) - min(known) > 0.15:
            flagged_mono = {i for i, m in enumerate(mono)
                            if m is not None and abs(m - median) > 0.075}
            checks.append((False, f'Mono differs by '
                           f'{max(known) - min(known):.2f} eV ('
                           + ', '.join(names[i] for i in sorted(flagged_mono))
                           + ')'))
        else:
            checks.append((True, 'No mono jumps'))

    corrections = {'': 'none', '_bam': '-BAM', '_pbam': '+BAM',
                   '_lam': '-LAM', '_plam': '+LAM'}

    def correction(run):
        if run.is_static:
            return '\u2014'
        tag = getattr(run, 'delay_tag', '')
        text = corrections.get(tag.replace('_neg', ''), tag)
        return text + (', sign -' if tag.endswith('_neg') else '')

    def cell(i, run, key):
        if key == 'type':
            text = 'Static' if run.is_static else 'Delay scan'
            return WARN.format(text) if mixed and run.is_static else text
        if key == 'detector':
            return str(getattr(run, 'DLD', getattr(run, 'detector', '')))
        if key == 'electrons':
            return f'{int(run.e_num):,}'
        if key == 'kepe':
            if np.ndim(run.KE) != 0:
                return NO_DATA
            text = f'{run.KE:g} / {run.PE:g}'
            return WARN.format(text) if i in flagged_ke else text
        if key == 'kerange':
            return span(run.KE_min, run.KE_max,
                        3 if file_type == 'MM' else 2)
        if key == 'berange':
            if not hasattr(run, 'BE_min') or missing(run, 'mono'):
                return NO_DATA
            return span(run.BE_min, run.BE_max)
        if key == 'mono':
            if mono[i] is None:
                return NO_DATA
            text = f'{mono[i]:.2f}'
            return WARN.format(text) if i in flagged_mono else text
        if key == 'delay':
            return '\u2014' if run.is_static else span(run.delay_min,
                                                        run.delay_max,
                                                        unit=' ps')
        if key == 'delaymean':
            value = number(run.delay_mean)
            return '\u2014' if run.is_static else (
                NO_DATA if value is None else value + ' ps')
        if key == 'correction':
            return correction(run)
        if key == 'macrob':
            return f'{int(run.B_num):,}'
        if key == 'microb':
            return str(run.MB_num) if np.ndim(run.MB_num) == 0 else NO_DATA
        if key == 'gmd':
            value = number(run.GMD_mean)
            return NO_DATA if missing(run, 'GMD') or value is None else value
        if key == 'gmdrange':
            return NO_DATA if missing(run, 'GMD') else span(run.GMD_min,
                                                             run.GMD_max)
        if key == 'diode':
            if missing(run, 'diode'):
                return NO_DATA
            value = number(np.nanmean(run.diode), 3)
            return NO_DATA if value is None else value
        if key == 'file':
            return re.split(r'[\\/]', str(run.file_full))[-1]
        return ''

    energy = 'TOF range' if file_type == 'MM' else 'KE range (eV)'
    keys = [('Type', 'type')] + ([] if file_type == 'MM' else
                                 [('Detector', 'detector')]) + [
            ('Electrons', 'electrons'), ('KE / PE (eV)', 'kepe'),
            (energy, 'kerange'), ('BE range (eV)', 'berange'),
            ('Mono (eV)', 'mono'), ('Delay range', 'delay'),
            ('Delay mean', 'delaymean'), ('Correction', 'correction'),
            ('MacroB', 'macrob'), ('MicroB', 'microb'),
            ('GMD mean', 'gmd'), ('GMD range', 'gmdrange'),
            ('Diode', 'diode'), ('File', 'file')]
    columns = []
    for title, key in keys:
        cells = []
        for i, run in enumerate(runs):
            try:
                cells.append(cell(i, run, key))
            except Exception:
                cells.append(NO_DATA)
        if any(c not in (NO_DATA, '\u2014') for c in cells):
            columns.append((title, cells))
    total = sum(int(run.e_num) for run in runs)
    if len(names) > 6:
        ordered = sorted(names, key=lambda n: [int(i) for i in
                                               re.findall(r'\d+', n)] or [0])
        run_list = f'{ordered[0]}\u2013{ordered[-1]}'
    else:
        run_list = ', '.join(names)
    header = (f'[b]{len(runs)} run{"s" if len(runs) > 1 else ""} '
              f'uploaded[/b]   {run_list}   \u00b7   '
              f'{total/1e6:.1f} M electrons   \u00b7   {elapsed:.1f} s')

    def plain(text):
        return re.sub(r'\[/?[a-z][^\]]*\]', '', text)
    lines = ['\t'.join(['Run'] + [title for title, cells in columns])]
    for i, name in enumerate(names):
        lines.append('\t'.join([name] + [plain(cells[i])
                                          for title, cells in columns]))
    text = '\n'.join([plain(header)] + [plain(t) for ok, t in checks]
                     + [''] + lines)
    return {'header': header, 'checks': checks, 'runs': names,
            'columns': columns, 'text': text}


def numbers(text, count=None, positive=False, integer=False):
    parts = [part.strip() for part in text.split(',')]
    try:
        values = [int(p) if integer else float(p) for p in parts]
    except ValueError:
        return None
    if count is not None and len(values) != count:
        return None
    if positive and any(v <= 0 for v in values):
        return None
    return values


def check_setting(text):
    return None if numbers(text, 1) else \
        'Expected a number with a dot, like 20.5'


def check_number(text):
    return None if numbers(text, 1) else 'Expected a number like 1328.2'


def check_step(text):
    return None if numbers(text, 1, positive=True) else \
        'Expected a positive number like 0.05'


def check_range(text):
    return None if numbers(text, 2) else 'Expected two numbers like -0.5,4'


def check_macrobunch(text):
    values = numbers(text, 2)
    if values is None:
        return 'Expected two numbers in % like 0,80'
    if not all(0 <= value <= 100 for value in values):
        return 'Expected values between 0 and 100, like 0,80'
    return None


def check_custom_filter(text):
    if config.file_type not in ('WESPE', 'MM'):
        return check_range(text)
    keys = ('x', 'y', 't', 'd', 'b', 'bam', 'mono')
    for part in text.split(';'):
        items = [item.strip() for item in part.split(',')]
        if len(items) != 3 or items[0].lower() not in keys:
            return ('Expected key,min,max like b,0,400\n'
                    'Keys: ' + ', '.join(keys))
        if numbers(','.join(items[1:]), 2) is None:
            return f'Expected two numbers after "{items[0]}"'
    return None


def check_dims(text):
    letters = text.strip().lower()
    if len(letters) not in (2, 3) or len(set(letters)) != len(letters) \
            or any(letter not in 'xytdbm' for letter in letters):
        return 'Expected 2 or 3 different letters from x, y, t, d, b, m'
    return None


def check_positions(text):
    parts = [part.strip().lower() for part in text.split(',')]
    if parts[0] == 'max':
        values = numbers(','.join(parts[1:])) if len(parts) > 1 else []
        if values is None or len(values) not in (0, 1, 3, 4):
            return ('Expected max, max,top%, max,top%,start,end\n'
                    'or max,top%,start,end,shift like max,10,100,105,0.05')
        if values and not 0 <= values[0] <= 100:
            return 'The first value is a percentage between 0 and 100'
        return None
    if parts[0] == 'cci':
        values = numbers(','.join(parts[1:])) if len(parts) > 1 else []
        if values is None or len(values) > 1:
            return 'Expected cci or cci,value like cci,-0.5'
        return None
    if parts[0] in ('cc', 'ccp', 'cct', 'main', 'sb'):
        return None
    if numbers(text) is None:
        return ('Expected numbers like -0.5,1\n'
                'or a keyword: Main, SB,hv, cci, cc, ccp, cct, max')
    return None


def check_widths(text):
    return None if numbers(text, positive=True) else \
        'Expected positive numbers like 0.5 or 0.5,1'


def check_folder(text):
    return None if os.path.isdir(text.strip()) else 'Folder not found'


def check_runs(text):
    parts = [part.strip() for part in text.split(',')]
    if not text.strip() or any(not part for part in parts):
        return 'Expected run numbers separated by commas, like 37378,37379'
    return None


class HoverHint(Label):
    def __init__(self, **kwargs):
        super().__init__(font_name=config.kivy_font,
                         font_size=config.kivy_font_size * 0.8,
                         color=(0, 0, 0, 1), markup=True,
                         padding=(10, 6),
                         size_hint=(None, None),
                         **kwargs)
        with self.canvas.before:
            Color(0.2, 0.2, 0.2, 1)
            self.frame = Rectangle()
            Color(1, 1, 0.88, 1)
            self.back = Rectangle()
        self.bind(texture_size=self.on_texture_size, pos=self.redraw,
                  size=self.redraw)
        self.target = None
        self.texts = {}
        self.errors = {}
        self.event = None
        Window.bind(mouse_pos=self.on_mouse_pos,
                    on_cursor_leave=lambda *args: self.reset())
        Window.bind(on_touch_down=lambda *args: self.reset())

    def on_texture_size(self, instance, size):
        self.size = size
        self.place()

    def redraw(self, *args):
        self.frame.pos = (self.x - 1, self.y - 1)
        self.frame.size = (self.width + 2, self.height + 2)
        self.back.pos = self.pos
        self.back.size = self.size

    def add(self, widget, text):
        self.texts[widget] = text

    def widget_at(self, pos):
        layers = [child for child in Window.children if child is not self]
        if not layers:
            return None
        top = layers[0]
        for widget in self.texts:
            if widget.get_root_window() is None or widget.disabled:
                continue
            root = widget
            while root.parent is not None and root.parent is not Window:
                root = root.parent
            if root is top and widget.collide_point(*widget.to_widget(*pos)):
                return widget
        return None

    def on_mouse_pos(self, window, pos):
        widget = self.widget_at(pos)
        if widget is self.target:
            return
        self.reset()
        if widget is not None:
            self.target = widget
            self.event = Clock.schedule_once(self.show, 1)

    def show(self, *args):
        text = self.texts[self.target]
        text = text() if callable(text) else text
        error = self.errors.get(self.target)
        if error:
            text = f'[color=c00000][b]{error}[/b][/color]' + (
                '\n' + text if text else '')
        if not text:
            return
        self.text = text
        if self.parent is None:
            Window.add_widget(self)
        self.place()

    def place(self):
        if self.target is None or self.parent is None:
            return
        x, y = self.target.to_window(self.target.x, self.target.y)
        y = y - self.height - 4
        if y < 0:
            y = y + self.height + self.target.height + 8
        self.pos = (max(0, min(x, Window.width - self.width)), y)

    def reset(self):
        if self.event is not None:
            self.event.cancel()
            self.event = None
        self.target = None
        if self.parent is not None:
            self.parent.remove_widget(self)


ON_OFF_OPTIONS = {'off': 'Off', 'on': 'On'}
FIT_OPTIONS = {'auto': 'Auto', 'voigt': 'Voigt', 'exp': 'Exp'}
SAVE_NC_OPTIONS = {'auto': 'Auto', 'off': 'Off', 'on': 'On',
                   'overwrite': 'Overwrite'}
BAM_COR_OPTIONS = {'off': 'Off', '+bam': '+BAM', '-bam': '-BAM',
                   '+lam': '+LAM', '-lam': '-LAM'}


def save_nc_mode(config):
    mode = str(getattr(config, 'save_nc', 'auto')).strip().lower()
    if mode not in ('off', 'on', 'overwrite'):
        mode = 'on' if getattr(config, 'file_type', '') == 'ALS' else 'off'
    return mode


def option_text(options, value, default):
    value = str(value).lower()
    if options is BAM_COR_OPTIONS:
        value = {'on': '-bam', 'bam': '-bam', 'lam': '-lam'}.get(value, value)
    return options.get(value, default)


def option_value(options, text):
    return {v: k for k, v in options.items()}[text]


FIELD_DEFAULTS = {'energy_step': '0.05',
                  'time_step': '0.1',
                  'dim_x_step': '0.05',
                  'dim_y_step': '0.1',
                  'dld_bins': '1500',
                  'bunch_selection': '4',
                  'dim_z_step': '0.1',
                  'macrobunch_range': '0,80',
                  'custom_filter': 'b,0,400',
                  'hist_dims': 'td'}
TOGGLE_NAMES = ('DLD_toggle', 'd2', 'd4', 'd5', 'f2', 'f5', 'map_mode',
                'h2', 'h3', 'h4', 'h5', 'i2', 'i5', 'j2', 'j3', 'j4',
                'create_plot_mode', 'k2', 'k3', 'k4', 'k5', 'k6', 'k7',
                'm2', 'm3', 'm4', 'm5', 'create_cut_plot_mode')
PRESET_FILE = os.path.join('packages', 'presets.json')
PRESET_FIELDS = ('d3', 'e3', 'e6', 'e9', 'f3', 'f6', 'hist_mode', 'i3',
                 'i6', 'l3', 'l6', 'h6')
PRESET_SPINNERS = ('save_map_format', 'fit_type')
PRESET_LABELS = ('e2', 'e5', 'e8')
PRESET_MANAGE = 'Manage…'
PRESET_NONE = 'Presets'


def read_presets():
    try:
        with open(PRESET_FILE, 'r') as json_file:
            store = json.load(json_file)
    except (OSError, ValueError):
        store = {}
    if not isinstance(store, dict):
        store = {}
    for key in ('modules', 'active'):
        if not isinstance(store.get(key), dict):
            store[key] = {}
    return store


def write_presets(store):
    with open(PRESET_FILE, 'w') as json_file:
        json.dump(store, json_file, indent=1)


def preset_names(store, module):
    return sorted(store['modules'].get(module, {}), key=str.lower)


def preset_summary(data, module):
    T = data.get('toggles', {})
    F = data.get('fields', {})
    L = data.get('labels', {})
    S = data.get('spinners', {})

    def on(name):
        return 'ON' if T.get(name) == 'down' else 'OFF'

    def energy(a, b):
        return 'Binding energy' if T.get(b) == 'down' else 'Kinetic energy'

    def mode(name):
        return L.get(name, '').replace('Mode: ', '')

    L = dict(L)
    for name in PRESET_LABELS:
        L[name] = L.get(name, '').replace(' step', '')

    hist = f"T0 {on('d2')} {F.get('d3', '')} ps · {energy('d4', 'd5')}"
    if module == 'WESPE':
        hist += f" · {L.get('DLD_toggle', '')}"
    binning = (f"{L.get('e2', '')} {F.get('e3', '')} · "
               f"{L.get('e5', '')} {F.get('e6', '')}")
    if module == 'MM':
        binning += (f" · {L.get('e8', '')} {F.get('e9', '')} · "
                    f"dims {F.get('hist_mode', '')}")
    prefix = '<' if T.get('h2') == 'down' else '>'
    flags = [text for name, text in (('k3', 'Difference'),
                                     ('k4', 'Waterfall'), ('k7', 'Align'),
                                     ('m2', 'Norm [0,1]'),
                                     ('m3', 'Norm [-1,1]'),
                                     ('m4', 'Smooth'), ('m5', 'd/dx'),
                                     ('k5', 'Add map'), ('k6', 'Legend'))
             if T.get(name) == 'down']
    slices = f"{L.get('k2', '')} · {F.get('l3', '')} / {F.get('l6', '')}"
    if flags:
        slices += ' · ' + ', '.join(flags)
    modes = (f"Map {mode('create_plot_mode')} {S.get('save_map_format', '')}"
             f" · Slices {mode('create_cut_plot_mode')}"
             f" · Fit {S.get('fit_type', '')}")
    if module in ('WESPE', 'ALS'):
        modes = mode('map_mode') + ' · ' + modes
    rows = [('Histogram', hist), ('Binning', binning),
            ('Filtering', f"{L.get('f2', '')} {F.get('f3', '')} · "
                          f"{L.get('f5', '')} {F.get('f6', '')}"),
            ('Plot', f"T0 {on('h2')} · Diff {on('h3')} {prefix} "
                     f"{F.get('h6', '')} ps · {energy('h4', 'h5')}"),
            ('ROI', f"{L.get('i2', '')} {F.get('i3', '')} · "
                    f"{L.get('i5', '')} {F.get('i6', '')}"),
            ('Normalizing', f"{L.get('j2', '')} · {L.get('j3', '')} · "
                            f"{L.get('j4', '')}"),
            ('Slices', slices), ('Modes', modes)]
    calib = data.get('calibration')
    if module == 'MM' and isinstance(calib, dict):
        rows.append(('Calibration',
                     f"{calib.get('active', '')} · Apply "
                     f"{'ON' if calib.get('enabled') else 'OFF'}"))
    return rows


DIF_DEFAULTS = {('ALS', True): '-300', ('ALS', False): '4000'}
STEP_KEYS = {'ALS': ('dld_bins', 'bunch_selection'),
             'MM': ('dim_x_step', 'dim_y_step')}


def read_config():
    with open('packages/config.json', 'r') as json_file:
        return json.load(json_file)


CALIB_FILE = os.path.join('packages', 'energy_calibrations.json')
CALIB_DEFAULTS = {'points': [['', ''], ['', ''], ['', '']],
                  'ref_be': '', 'ref_bias': '',
                  'binwidth': '6.875e-12', 'binning': '0', 'sign': '-1',
                  'init_energy_offset': '120',
                  'init_tof_distance': '0.924466',
                  'init_time_offset': '4.35308e-07',
                  'peak2': False, 'peak2_offset': '3.7',
                  'result': None}
CALIB_ADVANCED = [('binwidth', 'Binwidth (s)'), ('binning', 'Binning'),
                  ('sign', 'Sign (-1 BE, 1 KE)'),
                  ('init_energy_offset', 'Start energy offset (eV)'),
                  ('init_tof_distance', 'Start TOF distance (m)'),
                  ('init_time_offset', 'Start time offset (s)')]


def read_calibrations():
    try:
        with open(CALIB_FILE, 'r') as json_file:
            store = json.load(json_file)
    except (OSError, ValueError):
        store = {}
        old = read_config().get('tof_calibration')
        if isinstance(old, dict):
            store = {'active': 'Calibration 1',
                     'enabled': bool(old.pop('enabled', False)),
                     'calibrations': {'Calibration 1': old}}
    if not isinstance(store.get('calibrations'), dict):
        store['calibrations'] = {}
    if not store['calibrations']:
        store['calibrations']['Calibration 1'] = dict(CALIB_DEFAULTS)
    if store.get('active') not in store['calibrations']:
        store['active'] = next(iter(store['calibrations']))
    store['enabled'] = bool(store.get('enabled', False))
    return store


def write_calibrations(store):
    with open(CALIB_FILE, 'w') as json_file:
        json.dump(store, json_file, indent=1)


def calibration_entry(store, name):
    cal = dict(CALIB_DEFAULTS)
    cal.update(store['calibrations'].get(name) or {})
    return cal


def new_calibration_name(store, base='Calibration'):
    n = 1
    while f'{base} {n}' in store['calibrations']:
        n += 1
    return f'{base} {n}'


def active_calibration():
    store = read_calibrations()
    cal = calibration_entry(store, store['active'])
    if not store['enabled'] or not cal.get('result'):
        return None
    try:
        params = {name: float(cal['result'][name]['value'])
                  for name in ['energy_offset', 'tof_distance',
                               'time_offset']}
        params.update(binwidth=float(cal['binwidth']),
                      binning=int(float(cal['binning'])),
                      sign=float(cal['sign']))
    except (KeyError, TypeError, ValueError):
        return None
    return params


def calibration_text(cal):
    result = cal.get('result') or {}
    lines = [f"name: {cal.get('name', '')}"] if cal.get('name') else []
    for name in ['energy_offset', 'tof_distance', 'time_offset']:
        if name in result:
            err = result[name]['stderr']
            err = '' if err is None else f' +/- {err:.8g}'
            lines.append(f"{name}: {result[name]['value']:.8g}{err}")
    if 'max_dev' in result:
        lines.append(f"max_deviation: {result['max_dev']*1000:.1f} meV")
    if 'mean_dev' in result:
        lines.append(f"mean_deviation: {result['mean_dev']*1000:.1f} +/- "
                     f"{result['std_dev']*1000:.1f} meV")
    lines.append(f"reference: {cal.get('ref_be')} eV at "
                 f"{cal.get('ref_bias')} V")
    lines.append(f"binwidth: {cal.get('binwidth')}, binning: "
                 f"{cal.get('binning')}, sign: {cal.get('sign')}")
    peak2 = bool(cal.get('peak2'))
    if peak2:
        lines.append(f"second peak: reference + {cal.get('peak2_offset')} eV")
        lines.append('bias (V), TOF 1 (bins), TOF 2 (bins):')
    else:
        lines.append('bias (V), TOF (bins):')
    for point in cal.get('points', []):
        point = (list(point) + ['', ''])[:3]
        if str(point[0]).strip():
            lines.append(', '.join(str(i) for i in
                                   (point if peak2 else point[:2])
                                   if str(i).strip()))
    return '\n'.join(lines)


SLICE_MEMORY = {'entries': [], 'enabled': False, 'figures': [],
                'next_id': 1}
MEMORY_COLORS = ['tab:red', 'black', 'tab:green', 'tab:purple', 'tab:orange',
                 'tab:brown', 'tab:pink', 'tab:olive', 'tab:cyan']


MEMORY_KEYWORDS = ('cc', 'ccp', 'cct', 'cci', 'max')


def cut_signature(cut, family):
    attrs = cut.cut_info.attrs
    key = 'y' if cut.axis == 'Dim_x' else 'x'
    alt = '_a' if attrs.get(f'{key}_alt') is True else ''
    label = (f"{attrs.get(f'{key}_label{alt}', '')} "
             f"({attrs.get(f'{key}_units{alt}', '')})")
    return (cut.axis, label, family, bool(cut.arb_u),
            getattr(cut, 'cor_label', None), cut.en_calib == '-')


def memory_text(entry):
    axis, label, family, arb, cor, calib = entry['signature']
    return f"{label} · {family}"


def slice_axes(fig):
    return [ax for ax in fig.axes if ax.get_xlabel() and ax.get_ylabel()
            and not ax.images]


def dif_key(file_type, t0=True):
    return f'dif_below_{file_type}' if t0 else f'dif_above_{file_type}'


def dif_text(file_type, t0=True):
    default = DIF_DEFAULTS.get((file_type, t0), '-0.3' if t0 else '35.4')
    return str(read_config().get(dif_key(file_type, t0), default))


def reference_rows(t0, value):
    return {'below': value} if t0 else {'above': value}


def add_field_prefix(field, text):
    with field.canvas.after:
        Color(0.33, 0.33, 0.33, 1)
        rect = Rectangle()

    def place(*args):
        rect.pos = (field.x + 8, field.center_y - rect.size[1]/2)
        if field.padding[0] != rect.size[0] + 18:
            field.padding = [rect.size[0] + 18] + list(field.padding[1:])

    current = [text]

    def set_text(text):
        current[0] = text
        label = CoreLabel(text=text, font_name=config.kivy_font,
                          font_size=field.font_size*1.15, bold=True)
        label.refresh()
        rect.texture = label.texture
        rect.size = label.texture.size
        place()

    field.bind(pos=place, size=place, padding=place,
               font_size=lambda *args: set_text(current[0]))
    set_text(text)
    return set_text


def step_keys(file_type):
    return STEP_KEYS.get(file_type, ('energy_step', 'time_step'))


def field_text(key):
    return str(read_config().get(key, FIELD_DEFAULTS[key]))


def add_state_circle(button):
    def redraw(*args):
        size = button.font_size*0.62
        gap = size*0.55
        button.padding = (0, 0, size + gap, 0)
        x = (button.center_x - (size + gap)/2 + button.texture_size[0]/2
             + gap)
        y = button.center_y - size/2
        button.canvas.after.clear()
        with button.canvas.after:
            Color(1, 1, 1, 1)
            Line(circle=(x + size/2, y + size/2, size/2), width=1.4)
            if button.state == 'down':
                Ellipse(pos=(x + size*0.22, y + size*0.22),
                        size=(size*0.56, size*0.56))

    button.bind(pos=redraw, size=redraw, state=redraw, font_size=redraw,
                texture_size=redraw)


def fit_text(widget):
    if widget.halign == 'left':
        widget.bind(size=lambda w, size: setattr(w, 'text_size', size))
    return widget


def format_spinner(value, values, light=False):
    if light:
        image = 'atlas://data/images/defaulttheme/textinput'
        style = dict(background_normal=image,
                     background_down=image,
                     background_color=(1, 1, 1, 1),
                     font_name=config.kivy_font,
                     font_size=config.kivy_font_size,
                     color=(0, 0, 0, 1),
                     halign='left',
                     valign='middle',
                     padding=(6, 0))
        arrow_rgba = (0.2, 0.2, 0.2, 1)
    else:
        style = dict(bold=True,
                     background_color=config.kivy_color_button,
                     font_name=config.kivy_font,
                     font_size=config.kivy_font_size_title,
                     color=config.kivy_color_white)
        arrow_rgba = get_color_from_hex(config.kivy_color_white)
    spinner = Spinner(text=value if value in values else values[0],
                      values=values,
                      size_hint=(0.08, 1),
                      pos_hint={"center_x": 0.5, "center_y": 0.5},
                      option_cls=lambda **kwargs: fit_text(SpinnerOption(
                          **style, **kwargs)),
                      **style)
    if light:
        fit_text(spinner)
        container = spinner._dropdown.container
        with container.canvas.before:
            Color(1, 1, 1, 1)
            backing = Rectangle()
        container.bind(pos=lambda w, pos: setattr(backing, 'pos', pos),
                       size=lambda w, size: setattr(backing, 'size', size))
    with spinner.canvas.after:
        arrow_color = Color(rgba=arrow_rgba)
        arrow = Triangle()

    def redraw(*args):
        w = spinner.font_size * 0.45
        right = spinner.right - w * 0.6
        y = spinner.center_y
        arrow.points = (right - w, y + w / 4, right, y + w / 4,
                        right - w / 2, y - w / 4)
        if light:
            spinner.padding = (6, 0, w * 2.4, 0)
        else:
            spinner.padding = (0, 0, w * 2.4, 0)

    def resize_options(*args):
        for option in spinner._dropdown.container.children:
            option.height = spinner.height

    def fade(instance, disabled):
        arrow_color.a = 0.3 if disabled else 1

    spinner.bind(pos=redraw, size=redraw, font_size=redraw,
                 height=resize_options, is_open=resize_options,
                 disabled=fade)
    return spinner


class MainApp(App):
    def build(self):
        ExceptionManager.add_handler(ErrorHandler())
        # returns a window object with all it's widgets
        self.title = 'PESdata'
        self.window = BoxLayout(orientation='vertical',
                                spacing=10, padding=10)
        self.top = BoxLayout(orientation='horizontal',
                             size_hint=(1, 0.5),
                             pos_hint={"center_x": 0.55, "center_y": 0.575})
        self.box1 = BoxLayout(orientation='horizontal',
                              size_hint=(1, 0.5))
        self.box2 = BoxLayout(orientation='horizontal',
                              size_hint=(1, 0.5))
        self.box3 = BoxLayout(orientation='horizontal',
                              size_hint=(1, 0.5))
        self.box4 = BoxLayout(orientation='horizontal',
                              size_hint=(1, 0.5))
        self.box5 = BoxLayout(orientation='horizontal',
                              size_hint=(1, 0.5))
        self.box6 = BoxLayout(orientation='horizontal',
                              size_hint=(1, 0.5))
        self.box7 = BoxLayout(orientation='horizontal',
                              size_hint=(1, 0.5))
        self.box8 = BoxLayout(orientation='horizontal',
                              size_hint=(1, 0.5))
        self.box9 = BoxLayout(orientation='horizontal',
                              size_hint=(1, 0.5))
        self.box10 = BoxLayout(orientation='horizontal',
                               size_hint=(1, 0.5))
        self.box11 = BoxLayout(orientation='horizontal',
                               size_hint=(1, 0.5))
        self.box12 = BoxLayout(orientation='horizontal',
                               size_hint=(1, 0.5))
        self.box13 = BoxLayout(orientation='horizontal',
                               size_hint=(1, 0.5))
        self.box14 = BoxLayout(orientation='horizontal',
                               size_hint=(1, 0.5))
        self.box15 = BoxLayout(orientation='horizontal',
                               size_hint=(1, 0.5))
        self.box16 = BoxLayout(orientation='horizontal',
                               size_hint=(1, 0.1))

        self.window.size_hint = (0.85, 0.95)
        self.window.pos_hint = {"center_x": 0.5, "center_y": 0.5}

        '''
        TITLE
        '''
        self.title_text = Label(
                            text="PESdata",
                            font_size=config.kivy_font_size_title*2,
                            color=config.kivy_color_title,
                            font_name=config.kivy_font
                            )
        self.top.add_widget(self.title_text)

        '''
        DIRECTORY INPUT
        '''
        # label
        self.directory_label = Label(
                            text="File directory",
                            font_size=config.kivy_font_size_title,
                            color=config.kivy_color_title,
                            bold=True,
                            pos_hint={"center_x": 0.5, "center_y": 0.5},
                            size_hint=(0.5, 1),
                            font_name=config.kivy_font
                            )
        self.box1.add_widget(self.directory_label)

        # input
        self.directory_input = TextInput(
                        text=config.file_dir,
                        multiline=True,
                        pos_hint={"center_x": 0.5, "center_y": 0.5},
                        size_hint=(0.8, 0.8),
                        font_name=config.kivy_font,
                        font_size=config.kivy_font_size
                        )
        self.box1.add_widget(self.directory_input)
        self.directory_input.bind(on_double_tap=self.suggestion_dir)
        add_field_icon(self.directory_input, 'packages/icon_folder.png',
                       self.choose_folder)

        self.DLD_label = Label(
                            text="Detector:",
                            font_size=config.kivy_font_size_title,
                            color=config.kivy_color_title,
                            bold=True,
                            pos_hint={"center_x": 0.5, "center_y": 0.5},
                            size_hint=(0.2, 1),
                            font_name=config.kivy_font
                            )
        if config.file_type == 'WESPE':
            self.box1.add_widget(self.DLD_label)
            self.directory_input.size_hint = (0.8, 0.8)
        else:
            self.directory_input.size_hint = (1, 0.8)

        '''
        SCAN NAME INPUT
        '''
        # label
        self.run_numbers_label = Label(
                            text="Run numbers",
                            font_size=config.kivy_font_size_title,
                            color=config.kivy_color_title,
                            bold=True,
                            pos_hint={"center_x": 0.5, "center_y": 0.5},
                            size_hint=(0.5, 1),
                            font_name=config.kivy_font
                            )
        self.box2.add_widget(self.run_numbers_label)
        # input
        self.run_numbers_input = TextInput(
                        text=config.run_numbers,
                        multiline=True,
                        size_hint=(0.8, 0.8),
                        pos_hint={"center_x": 0.5, "center_y": 0.5},
                        font_name=config.kivy_font,
                        font_size=config.kivy_font_size
                        )
        self.box2.add_widget(self.run_numbers_input)
        self.run_numbers_input.bind(on_double_tap=self.suggestion)
        add_field_icon(self.run_numbers_input, 'packages/icon_list.png',
                       self.choose_runs)

        self.DLD_toggle = ToggleButton(text='DLD4Q',
                                       state='down',
                                       font_name=config.kivy_font,
                                       font_size=config.kivy_font_size,
                                       pos_hint={"center_x": 0.5,
                                                 "center_y": 0.49},
                                       size_hint=(0.2, 0.8)
                                       )
        self.DLD_toggle.bind(on_press=self.callback_DLD)
        if config.file_type == 'WESPE':
            self.box2.add_widget(self.DLD_toggle)
            self.run_numbers_input.size_hint = (0.8, 0.8)
        else:
            self.run_numbers_input.size_hint = (1, 0.8)
        self.calib_btn = Button(text='', size_hint=(None, 0.8),
                                pos_hint={"center_x": 0.5, "center_y": 0.49},
                                background_color=config.kivy_color_button)
        with self.calib_btn.canvas.after:
            Color(1, 1, 1, 1)
            calib_lines = [Line(width=1.5, cap='round') for i in range(3)]
            calib_knobs = [Ellipse() for i in range(3)]
            self.calib_dot_color = Color(1, 0.82, 0.3, 0)
            calib_dot = Ellipse()

        def place_calib(*args):
            button = self.calib_btn
            button.width = button.height
            size = button.height*0.5
            x0 = button.center_x - size/2
            knob = size*0.28
            for i, at in enumerate([0.75, 0.3, 0.55]):
                y = button.center_y + size*(0.35 - 0.35*i)
                calib_lines[i].points = [x0, y, x0 + size, y]
                calib_knobs[i].size = (knob, knob)
                calib_knobs[i].pos = (x0 + size*at - knob/2, y - knob/2)
            dot = button.height*0.2
            calib_dot.size = (dot, dot)
            calib_dot.pos = (button.right - dot*1.4, button.top - dot*1.4)

        self.calib_btn.bind(pos=place_calib, size=place_calib,
                            on_release=lambda *a: self.show_calibration())
        self.calib_gap = Widget(size_hint=(None, 1), width=8)
        self.calib_pad = Widget(size_hint=(None, 1))
        self.calib_btn.bind(width=lambda w, v: setattr(self.calib_pad,
                                                       'width', v + 8))
        self.update_calib_button(config.file_type)
        '''UPLOAD RUNS BUTTON'''
        self.upload_runs = Button(
                          text="Upload runs",
                          bold=True,
                          background_color=config.kivy_color_button,
                          font_name=config.kivy_font,
                          font_size=config.kivy_font_size_title,
                          color=config.kivy_color_white,
                          size_hint=(0.8, 1),
                          pos_hint={"center_x": 0.5, "center_y": 0.5}
                          )

        self.upload_runs.bind(on_press=self.callback_1_0)
        self.upload_runs.bind(on_release=self.callback_1)
        self.box3.add_widget(self.upload_runs)
        self.upload_runs.size_hint = (0.67, 1)
        self.build_preset_spinner()
        self.box3.add_widget(self.preset_spinner)

        settings_popup = Button(text='App settings',
                                bold=True,
                                background_color='#09ff00',
                                font_name=config.kivy_font,
                                font_size=config.kivy_font_size_title,
                                color=config.kivy_color_white,
                                size_hint=(0.2, 1),
                                pos_hint={"center_x": 0.5, "center_y": 0.5}
                                )
        settings_popup.bind(on_press=self.settings_popup_callback)
        self.box3.add_widget(settings_popup)
        '''
        CREATE MAP PARAMETERS
        '''
        # label
        d1 = Label(
                    text="Histogram parameters",
                    font_size=config.kivy_font_size_title,
                    color=config.kivy_color_title,
                    bold=True,
                    font_name=config.kivy_font,
                    size_hint=(0.5, 1),
                    halign='center'
                    )
        # t0 toggle
        self.d2 = ToggleButton(text='T0: OFF',
                               state='normal',
                               font_name=config.kivy_font,
                               font_size=config.kivy_font_size,
                               pos_hint={"center_x": 0.5, "center_y": 0.5},
                               size_hint=(0.275, 1)
                               )
        self.d2.bind(on_press=self.callback_d2)
        # t0 input
        self.d3 = TextInput(text=config.t_zero,
                            multiline=False,
                            pos_hint={"center_x": 0.5, "center_y": 0.5},
                            size_hint=(0.15, 0.7),
                            font_name=config.kivy_font,
                            font_size=config.kivy_font_size
                            )

        d3_l = Label(text='ps',
                     font_size=config.kivy_font_size_title,
                     color=config.kivy_color_white,
                     font_name=config.kivy_font,
                     pos_hint={"center_x": 0.5, "center_y": 0.5},
                     size_hint=(0.075, 1),
                     halign='center'
                     )
        # KE button
        self.d4 = ToggleButton(text='Kinetic energy',
                               group='energy_axis_input',
                               state='down',
                               pos_hint={"center_x": 0.5, "center_y": 0.5},
                               size_hint=(0.25, 1),
                               font_name=config.kivy_font,
                               font_size=config.kivy_font_size,
                               allow_no_selection=False
                               )
        # BE button
        self.d5 = ToggleButton(text='Binding energy',
                               group='energy_axis_input',
                               pos_hint={"center_x": 0.5, "center_y": 0.5},
                               size_hint=(0.25, 1),
                               font_name=config.kivy_font,
                               font_size=config.kivy_font_size,
                               allow_no_selection=False
                               )
        # add widgets to the line
        self.box4.add_widget(d1)
        self.box4.add_widget(self.d2)
        self.box4.add_widget(self.d3)
        self.box4.add_widget(d3_l)
        self.box4.add_widget(self.d4)
        self.box4.add_widget(self.d5)
        '''
        Binning
        '''
        # label
        self.e1 = Label(
                        text="Binning",
                        font_size=config.kivy_font_size_title,
                        color=config.kivy_color_title,
                        bold=True,
                        font_name=config.kivy_font,
                        size_hint=(0.5, 1)
                        )
        # E step label
        self.e2 = Label(text='Energy step',
                        font_size=config.kivy_font_size_title,
                        color=config.kivy_color_white,
                        font_name=config.kivy_font,
                        pos_hint={"center_x": 0.5, "center_y": 0.5},
                        size_hint=(0.275, 1),
                        halign='center'
                        )
        # E step input
        self.e3 = TextInput(text='0.05',
                            multiline=False,
                            pos_hint={"center_x": 0.5, "center_y": 0.5},
                            size_hint=(0.15, 0.7),
                            font_name=config.kivy_font,
                            font_size=config.kivy_font_size
                            )
        self.e4 = Label(text='eV',
                        font_size=config.kivy_font_size_title,
                        color=config.kivy_color_white,
                        font_name=config.kivy_font,
                        pos_hint={"center_x": 0.5, "center_y": 0.5},
                        size_hint=(0.075, 1),
                        halign='center'
                        )
        # T step label
        self.e5 = Label(text='Time step',
                        font_size=config.kivy_font_size_title,
                        color=config.kivy_color_white,
                        font_name=config.kivy_font,
                        pos_hint={"center_x": 0.5, "center_y": 0.5},
                        size_hint=(0.275, 1),
                        halign='center'
                        )
        # T step input
        self.e6 = TextInput(text='0.1',
                            multiline=False,
                            pos_hint={"center_x": 0.5, "center_y": 0.5},
                            size_hint=(0.15, 0.7),
                            font_name=config.kivy_font,
                            font_size=config.kivy_font_size
                            )
        self.e7 = Label(text='ps',
                        font_size=config.kivy_font_size_title,
                        color=config.kivy_color_white,
                        font_name=config.kivy_font,
                        pos_hint={"center_x": 0.5, "center_y": 0.5},
                        size_hint=(0.075, 1),
                        halign='center'
                        )
        # Z step label
        self.e8 = Label(text='Dim Z step',
                        font_size=config.kivy_font_size_title,
                        color=config.kivy_color_white,
                        font_name=config.kivy_font,
                        pos_hint={"center_x": 0.5, "center_y": 0.5},
                        size_hint=(0.275, 1),
                        halign='center'
                        )
        # Z step input
        self.e9 = TextInput(text=field_text('dim_z_step'),
                            multiline=False,
                            pos_hint={"center_x": 0.5, "center_y": 0.5},
                            size_hint=(0.15, 0.7),
                            font_name=config.kivy_font,
                            font_size=config.kivy_font_size
                            )
        self.e10 = Label(text='a.u.',
                         font_size=config.kivy_font_size_title,
                         color=config.kivy_color_white,
                         font_name=config.kivy_font,
                         pos_hint={"center_x": 0.5, "center_y": 0.5},
                         size_hint=(0.075, 1),
                         halign='center'
                         )

        # add widgets to the line
        self.box5.add_widget(self.e1)
        self.box5.add_widget(self.e2)
        self.box5.add_widget(self.e3)
        self.box5.add_widget(self.e4)
        self.box5.add_widget(self.e5)
        self.box5.add_widget(self.e6)
        self.box5.add_widget(self.e7)
        if config.file_type == 'MM':
            self.box5.add_widget(self.e8)
            self.box5.add_widget(self.e9)
            self.box5.add_widget(self.e10)
            for i in [2, 5, 8]:
                getattr(self, f'e{i}').size_hint = (0.1833, 1)
            for i in [3, 6, 9]:
                getattr(self, f'e{i}').size_hint = (0.1, 0.7)
            for i in [4, 7, 10]:
                getattr(self, f'e{i}').size_hint = (0.05, 1)
        '''
        BUNCH FILTERING
        '''
        # label
        f1 = Label(
                    text="Filtering",
                    font_size=config.kivy_font_size_title,
                    color=config.kivy_color_title,
                    bold=True,
                    font_name=config.kivy_font,
                    size_hint=(0.5, 1),
                    halign='center'
                    )
        # MacroB toggle
        self.f2 = ToggleButton(text='MacroB: OFF',
                               state='normal',
                               font_name=config.kivy_font,
                               font_size=config.kivy_font_size,
                               pos_hint={"center_x": 0.5, "center_y": 0.5},
                               size_hint=(0.275, 1)
                               )
        self.f2.bind(on_press=self.callback_f2)
        # MacroB input
        self.f3 = TextInput(text=field_text('macrobunch_range'),
                            multiline=False,
                            pos_hint={"center_x": 0.5, "center_y": 0.5},
                            size_hint=(0.15, 0.7),
                            font_name=config.kivy_font,
                            font_size=config.kivy_font_size
                            )
        f4 = Label(text='%',
                   font_size=config.kivy_font_size_title,
                   color=config.kivy_color_white,
                   font_name=config.kivy_font,
                   pos_hint={"center_x": 0.5, "center_y": 0.5},
                   size_hint=(0.075, 1),
                   halign='center'
                   )
        # MicroB toggle
        self.f5 = ToggleButton(text='Custom: OFF',
                               state='normal',
                               font_name=config.kivy_font,
                               font_size=config.kivy_font_size,
                               pos_hint={"center_x": 0.5, "center_y": 0.5},
                               size_hint=(0.275, 1)
                               )
        self.f5.bind(on_press=self.callback_f5)
        # MicroB input
        self.f6 = TextInput(text=field_text('custom_filter'),
                            multiline=False,
                            pos_hint={"center_x": 0.5, "center_y": 0.5},
                            size_hint=(0.15, 0.7),
                            font_name=config.kivy_font,
                            font_size=config.kivy_font_size
                            )
        f7 = Label(text='u.',
                   font_size=config.kivy_font_size_title,
                   color=config.kivy_color_white,
                   font_name=config.kivy_font,
                   pos_hint={"center_x": 0.5, "center_y": 0.5},
                   size_hint=(0.075, 1),
                   halign='center'
                   )
        # add widgets to the line
        self.box6.add_widget(f1)
        self.box6.add_widget(self.f2)
        self.box6.add_widget(self.f3)
        self.box6.add_widget(f4)
        self.box6.add_widget(self.f5)
        self.box6.add_widget(self.f6)
        self.box6.add_widget(f7)
        '''CREATE MAP BUTTON'''
        self.create_map = Button(text="Compute histogram",
                                 bold=True,
                                 background_color=config.kivy_color_button,
                                 font_name=config.kivy_font,
                                 font_size=config.kivy_font_size_title,
                                 color=config.kivy_color_white,
                                 size_hint=(0.8, 1),
                                 pos_hint={"center_x": 0.5, "center_y": 0.5}
                                 )
        self.create_map.bind(on_press=self.callback_2_0)
        self.create_map.bind(on_release=self.callback_2)
        self.box7.add_widget(self.create_map)

        self.map_mode = ToggleButton(
                                     text='Mode: Time delay',
                                     bold=True,
                                     background_color=config.kivy_color_button,
                                     font_name=config.kivy_font,
                                     font_size=config.kivy_font_size_title,
                                     color=config.kivy_color_white,
                                     size_hint=(0.2, 1),
                                     pos_hint={"center_x": 0.5,
                                               "center_y": 0.5},
                                     halign='center'
                                     )
        self.map_mode.bind(on_press=self.create_plot_mode_callback)

        self.hist_mode_label = Button(text="Select dims:",
                                      bold=True,
                                      background_color=config.kivy_color_button,
                                      font_name=config.kivy_font,
                                      font_size=config.kivy_font_size_title,
                                      color=config.kivy_color_white,
                                      size_hint=(0.15, 1),
                                      pos_hint={"center_x": 0.5,
                                                "center_y": 0.5}
                                      )

        self.hist_mode = TextInput(text=field_text('hist_dims'),
                                   multiline=False,
                                   pos_hint={"center_x": 0.5,
                                             "center_y": 0.5165},
                                   size_hint=(0.05, 0.974),
                                   font_name=config.kivy_font,
                                   font_size=config.kivy_font_size_title,
                                   background_color='#09ff00',
                                   foreground_color=config.kivy_color_white,
                                   padding=[0, 22, 0, 0],
                                   background_normal='packages/normal.png',
                                   background_active='packages/normal.png',
                                   halign='center',
                                   )
        if config.file_type == 'MM':
            self.box7.add_widget(self.hist_mode_label)
            self.box7.add_widget(self.hist_mode)
        elif config.file_type == 'WESPE' or config.file_type == 'ALS':
            self.box7.add_widget(self.map_mode)

        '''
        DELAY-ENERGY PLOT PARAMETERS
        '''
        # label
        h1 = Label(
                    text="Plot parameters",
                    font_size=config.kivy_font_size_title,
                    color=config.kivy_color_title,
                    bold=True,
                    font_name=config.kivy_font,
                    size_hint=(0.5, 1),
                    halign='center'
                    )
        # t0 toggle
        self.h2 = ToggleButton(text='T0',
                               state='normal',
                               font_name=config.kivy_font,
                               font_size=config.kivy_font_size,
                               pos_hint={"center_x": 0.5, "center_y": 0.5},
                               size_hint=(0.1375, 1)
                               )
        add_state_circle(self.h2)
        # Difference plot toggle
        self.h3 = ToggleButton(text='Diff',
                               state='normal',
                               font_name=config.kivy_font,
                               font_size=config.kivy_font_size,
                               pos_hint={"center_x": 0.5, "center_y": 0.5},
                               size_hint=(0.1375, 1)
                               )
        add_state_circle(self.h3)
        self.h6 = TextInput(text=dif_text(config.file_type, False),
                            multiline=False,
                            pos_hint={"center_x": 0.5, "center_y": 0.5},
                            size_hint=(0.15, 0.7),
                            font_name=config.kivy_font,
                            font_size=config.kivy_font_size
                            )
        self.h6_prefix = add_field_prefix(self.h6, '>')
        self.h2.bind(state=self.callback_h2)
        self.h7 = Label(text='ps',
                        font_size=config.kivy_font_size_title,
                        color=config.kivy_color_white,
                        font_name=config.kivy_font,
                        pos_hint={"center_x": 0.5, "center_y": 0.5},
                        size_hint=(0.075, 1),
                        halign='center'
                        )
        # KE
        self.h4 = ToggleButton(text='Kinetic energy',
                               state='down',
                               font_name=config.kivy_font,
                               font_size=config.kivy_font_size,
                               pos_hint={"center_x": 0.5, "center_y": 0.5},
                               size_hint=(0.25, 1),
                               group='KE/BE plot',
                               allow_no_selection=False
                               )
        # BE
        self.h5 = ToggleButton(text='Binding energy',
                               state='normal',
                               font_name=config.kivy_font,
                               font_size=config.kivy_font_size,
                               pos_hint={"center_x": 0.5, "center_y": 0.5},
                               size_hint=(0.25, 1),
                               group='KE/BE plot',
                               allow_no_selection=False
                               )
        # add widgets to the line
        self.box8.add_widget(h1)
        self.box8.add_widget(self.h2)
        self.box8.add_widget(self.h3)
        self.box8.add_widget(self.h6)
        self.box8.add_widget(self.h7)
        self.box8.add_widget(self.h4)
        self.box8.add_widget(self.h5)
        '''
        ROI PLOT PARAMETERS
        '''
        # label
        self.i1 = Label(
                    text="Delay/Energy ROI",
                    font_size=config.kivy_font_size_title,
                    color=config.kivy_color_title,
                    bold=True,
                    font_name=config.kivy_font,
                    size_hint=(0.5, 1),
                    halign='center'
                    )
        # Energy ROI toggle
        self.i2 = ToggleButton(text='Energy: OFF',
                               state='normal',
                               font_name=config.kivy_font,
                               font_size=config.kivy_font_size,
                               pos_hint={"center_x": 0.5, "center_y": 0.5},
                               size_hint=(0.275, 1)
                               )
        # Energy ROI input
        self.i3 = TextInput(text=config.en_ROI,
                            multiline=False,
                            pos_hint={"center_x": 0.5, "center_y": 0.5},
                            size_hint=(0.15, 0.7),
                            font_name=config.kivy_font,
                            font_size=config.kivy_font_size
                            )
        self.i4 = Label(text='eV',
                        font_size=config.kivy_font_size_title,
                        color=config.kivy_color_white,
                        font_name=config.kivy_font,
                        pos_hint={"center_x": 0.5, "center_y": 0.5},
                        size_hint=(0.075, 1),
                        halign='center'
                        )
        # Delay ROI toggle
        self.i5 = ToggleButton(text='Delay: OFF',
                               state='normal',
                               font_name=config.kivy_font,
                               font_size=config.kivy_font_size,
                               pos_hint={"center_x": 0.5, "center_y": 0.5},
                               size_hint=(0.275, 1)
                               )
        # Delay ROI input
        self.i6 = TextInput(text=config.t_ROI,
                            multiline=False,
                            pos_hint={"center_x": 0.5, "center_y": 0.5},
                            size_hint=(0.15, 0.7),
                            font_name=config.kivy_font,
                            font_size=config.kivy_font_size
                            )
        self.i7 = Label(text='ps',
                        font_size=config.kivy_font_size_title,
                        color=config.kivy_color_white,
                        font_name=config.kivy_font,
                        pos_hint={"center_x": 0.5, "center_y": 0.5},
                        size_hint=(0.075, 1),
                        halign='center'
                        )

        # add widgets to the line
        self.box9.add_widget(self.i1)
        self.box9.add_widget(self.i2)
        self.box9.add_widget(self.i3)
        self.box9.add_widget(self.i4)
        self.box9.add_widget(self.i5)
        self.box9.add_widget(self.i6)
        self.box9.add_widget(self.i7)

        '''
        NORMALIZING PARAMETERS
        '''
        # label
        j1 = Label(
                    text="Normalizing",
                    font_size=config.kivy_font_size_title,
                    color=config.kivy_color_title,
                    bold=True,
                    font_name=config.kivy_font,
                    size_hint=(0.5, 1),
                    halign='center'
                    )
        # Total electrons norm
        if config.file_type in ['MM']:
            t_e_n_state = 'normal'
            t_e_n_text = 'Electrons per dim: OFF'
        else:
            t_e_n_state = 'down'
            t_e_n_text = 'Electrons per dim: ON'
        self.j2 = ToggleButton(text=t_e_n_text,
                               state=t_e_n_state,
                               font_name=config.kivy_font,
                               font_size=config.kivy_font_size,
                               pos_hint={"center_x": 0.5, "center_y": 0.5},
                               size_hint=(0.333, 1)
                               )
        self.j2.bind(on_press=self.callback_j2)
        # [0,1] norm
        self.j3 = ToggleButton(text='[0,1]: OFF',
                               state='normal',
                               font_name=config.kivy_font,
                               font_size=config.kivy_font_size,
                               pos_hint={"center_x": 0.5, "center_y": 0.5},
                               size_hint=(0.333, 1)
                               )
        self.j3.bind(on_press=self.callback_j3)
        # [-1,1] norm
        self.j4 = ToggleButton(text='[-1,1]: OFF',
                               state='normal',
                               font_name=config.kivy_font,
                               font_size=config.kivy_font_size,
                               pos_hint={"center_x": 0.5, "center_y": 0.5},
                               size_hint=(0.333, 1)
                               )
        self.j4.bind(on_press=self.callback_j4)

        # add widgets to the line
        self.box10.add_widget(j1)
        self.box10.add_widget(self.j2)
        self.box10.add_widget(self.j3)
        self.box10.add_widget(self.j4)

        '''CREATE PLOT'''
        self.create_plot = Button(text="Create visualization",
                                  bold=True,
                                  background_color=config.kivy_color_button,
                                  font_name=config.kivy_font,
                                  font_size=config.kivy_font_size_title,
                                  color=config.kivy_color_white,
                                  size_hint=(0.8, 1),
                                  pos_hint={"center_x": 0.5, "center_y": 0.5}
                                  )
        self.create_plot.bind(on_press=self.callback_3_0)
        self.create_plot.bind(on_release=self.callback_3)
        self.box11.add_widget(self.create_plot)

        save_map = Button(text="Save",
                          bold=True,
                          background_color=config.kivy_color_button,
                          font_name=config.kivy_font,
                          font_size=config.kivy_font_size_title,
                          color=config.kivy_color_white,
                          size_hint=(0.12, 1),
                          pos_hint={"center_x": 0.5, "center_y": 0.5}
                          )
        save_map.bind(on_press=self.callback_save_map)
        self.box11.add_widget(save_map)

        self.save_map_format = format_spinner(
            getattr(config, 'map_export_format', '.dat'),
            ('.dat', '.ibw', '.tiff'))
        self.save_map_format.bind(text=self.save_map_format_callback)
        self.box11.add_widget(self.save_map_format)

        self.create_plot_mode = ToggleButton(
                                     text='Mode: PyQt',
                                     bold=True,
                                     background_color=config.kivy_color_button,
                                     font_name=config.kivy_font,
                                     font_size=config.kivy_font_size_title,
                                     color=config.kivy_color_white,
                                     size_hint=(0.2, 1),
                                     pos_hint={"center_x": 0.5,
                                               "center_y": 0.5},
                                     halign='center'
                                     )
        self.create_plot_mode.bind(on_press=self.create_plot_mode_callback)
        self.box11.add_widget(self.create_plot_mode)

        '''
        CREATE MAP CUT PARAMETERS
        '''
        # label
        k1 = Label(
                    text="Slice mode",
                    font_size=config.kivy_font_size_title,
                    color=config.kivy_color_title,
                    bold=True,
                    font_name=config.kivy_font,
                    size_hint=(0.5, 1),
                    halign='center'
                    )

        # Time axis toggle
        self.k2 = ToggleButton(text='Time axis',
                               state='down',
                               pos_hint={"center_x": 0.5, "center_y": 0.5},
                               size_hint=(0.28, 1),
                               background_normal='packages/normal.png',
                               background_down='packages/down.png',
                               font_name=config.kivy_font,
                               font_size=config.kivy_font_size_title,
                               opacity=0.85,
                               )
        # Add waterfall toggle
        self.k4 = ToggleButton(text='Waterfall: OFF',
                               state='normal',
                               pos_hint={"center_x": 0.5, "center_y": 0.5},
                               size_hint=(0.16, 1),
                               font_name=config.kivy_font,
                               font_size=config.kivy_font_size,
                               )
        self.k4.bind(on_press=self.callback_k4)
        # Align slices
        self.k7 = ToggleButton(text='Align: OFF',
                               state='normal',
                               font_name=config.kivy_font,
                               font_size=config.kivy_font_size,
                               pos_hint={"center_x": 0.5, "center_y": 0.5},
                               size_hint=(0.16, 1)
                               )
        self.k7.bind(on_press=self.callback_k7)
        # Add map
        self.k5 = ToggleButton(text='Add map: ON',
                               state='down',
                               font_name=config.kivy_font,
                               font_size=config.kivy_font_size,
                               pos_hint={"center_x": 0.5, "center_y": 0.5},
                               size_hint=(0.2, 1)
                               )
        self.k5.bind(on_press=self.callback_k5)
        # Add legend
        self.k6 = ToggleButton(text='Legend: ON',
                               state='down',
                               font_name=config.kivy_font,
                               font_size=config.kivy_font_size,
                               pos_hint={"center_x": 0.5, "center_y": 0.5},
                               size_hint=(0.2, 1)
                               )
        self.k6.bind(on_press=self.callback_k6)
        # add widgets to the line
        self.box12.add_widget(k1)
        self.box12.add_widget(self.k2)
        self.box12.add_widget(self.k4)
        self.box12.add_widget(self.k7)
        self.box12.add_widget(self.k5)
        self.box12.add_widget(self.k6)
        '''
        Cut parameters
        '''
        # label
        l1 = Label(
                    text="Parameters",
                    font_size=config.kivy_font_size_title,
                    color=config.kivy_color_title,
                    bold=True,
                    font_name=config.kivy_font,
                    size_hint=(0.5, 1)
                    )
        # E step label
        l2 = Label(text='Position',
                   font_size=config.kivy_font_size_title,
                   color=config.kivy_color_white,
                   font_name=config.kivy_font,
                   pos_hint={"center_x": 0.5, "center_y": 0.5},
                   size_hint=(0.19, 1),
                   halign='center'
                   )
        # E step input
        self.l3 = TextInput(text=config.cut_pos,
                            multiline=False,
                            pos_hint={"center_x": 0.5, "center_y": 0.5},
                            size_hint=(0.13, 0.7),
                            font_name=config.kivy_font,
                            font_size=config.kivy_font_size
                            )
        self.l4 = Label(text='ps/eV',
                        font_size=config.kivy_font_size_title,
                        color=config.kivy_color_white,
                        font_name=config.kivy_font,
                        pos_hint={"center_x": 0.5, "center_y": 0.5},
                        size_hint=(0.11, 1),
                        halign='center'
                        )
        # T step label
        l5 = Label(text='Width',
                   font_size=config.kivy_font_size_title,
                   color=config.kivy_color_white,
                   font_name=config.kivy_font,
                   pos_hint={"center_x": 0.5, "center_y": 0.5},
                   size_hint=(0.13, 1),
                   halign='center'
                   )
        # T step input
        self.l6 = TextInput(text=config.cut_width,
                            multiline=False,
                            pos_hint={"center_x": 0.5, "center_y": 0.5},
                            size_hint=(0.12, 0.7),
                            font_name=config.kivy_font,
                            font_size=config.kivy_font_size
                            )
        self.l7 = Label(text='ps/eV',
                        font_size=config.kivy_font_size_title,
                        color=config.kivy_color_white,
                        font_name=config.kivy_font,
                        pos_hint={"center_x": 0.5, "center_y": 0.5},
                        size_hint=(0.12, 1),
                        halign='center'
                        )
        # Add difference toggle
        self.k3 = ToggleButton(text='Difference: OFF',
                               state='normal',
                               pos_hint={"center_x": 0.5, "center_y": 0.5},
                               size_hint=(0.2, 1),
                               font_name=config.kivy_font,
                               font_size=config.kivy_font_size,
                               )
        self.k3.bind(on_press=self.callback_k3)

        # add widgets to the line
        self.box13.add_widget(l1)
        self.box13.add_widget(l2)
        self.box13.add_widget(self.l3)
        self.box13.add_widget(self.l4)
        self.box13.add_widget(l5)
        self.box13.add_widget(self.l6)
        self.box13.add_widget(self.l7)
        self.box13.add_widget(self.k3)

        '''
        NORMALIZING PARAMETERS
        '''
        # label
        m1 = Label(
                    text="Processing",
                    font_size=config.kivy_font_size_title,
                    color=config.kivy_color_title,
                    bold=True,
                    font_name=config.kivy_font,
                    size_hint=(0.5, 1),
                    halign='center'
                    )
        # [0,1] norm
        self.m2 = ToggleButton(text='Norm [0,1]',
                               state='normal',
                               font_name=config.kivy_font,
                               font_size=config.kivy_font_size,
                               pos_hint={"center_x": 0.5, "center_y": 0.5},
                               size_hint=(0.19, 1)
                               )
        add_state_circle(self.m2)
        # [-1,1] norm
        self.m3 = ToggleButton(text='Norm [-1,1]',
                               state='normal',
                               font_name=config.kivy_font,
                               font_size=config.kivy_font_size,
                               pos_hint={"center_x": 0.5, "center_y": 0.5},
                               size_hint=(0.2, 1)
                               )
        add_state_circle(self.m3)
        # Smoothing
        self.m4 = ToggleButton(text='Smooth',
                               state='normal',
                               font_name=config.kivy_font,
                               font_size=config.kivy_font_size,
                               pos_hint={"center_x": 0.5, "center_y": 0.5},
                               size_hint=(0.17, 1)
                               )
        add_state_circle(self.m4)
        # Derivative
        self.m5 = ToggleButton(text='d/dx',
                               state='normal',
                               font_name=config.kivy_font,
                               font_size=config.kivy_font_size,
                               pos_hint={"center_x": 0.5, "center_y": 0.5},
                               size_hint=(0.14, 1)
                               )
        add_state_circle(self.m5)

        self.create_cut_fit_plot = Button(text="Fit",
                                          bold=True,
                                          background_color=config.kivy_color_button,
                                          font_name=config.kivy_font,
                                          font_size=config.kivy_font_size_title,
                                          color=config.kivy_color_white,
                                          size_hint=(0.19, 1),
                                          pos_hint={"center_x": 0.5,
                                                    "center_y": 0.5}
                                          )
        self.create_cut_fit_plot.bind(on_press=self.callback_5_0)
        self.create_cut_fit_plot.bind(on_release=self.callback_5)

        # add widgets to the line
        self.box14.add_widget(m1)
        self.box14.add_widget(self.m2)
        self.box14.add_widget(self.m3)
        self.box14.add_widget(self.m4)
        self.box14.add_widget(self.m5)
        self.box14.add_widget(self.create_cut_fit_plot)
        self.fit_type = format_spinner(
            option_text(FIT_OPTIONS, getattr(config, 'fit_type', 'auto'),
                        'Auto'),
            tuple(FIT_OPTIONS.values()))
        self.fit_type.size_hint = (0.11, 1)
        self.fit_type.bold = False
        self.fit_type.font_size = config.kivy_font_size
        self.fit_type.bind(text=self.fit_type_callback)
        self.box14.add_widget(self.fit_type)

        '''CREATE PLOT'''
        self.create_cut_plot = Button(text="Make slices",
                                      bold=True,
                                      background_color=config.kivy_color_button,
                                      font_name=config.kivy_font,
                                      font_size=config.kivy_font_size_title,
                                      color=config.kivy_color_white,
                                      size_hint=(0.8, 1),
                                      pos_hint={"center_x": 0.5,
                                                "center_y": 0.5}
                                      )
        self.create_cut_plot.bind(on_press=self.callback_4_0)
        self.create_cut_plot.bind(on_release=self.callback_4)
        self.box15.add_widget(self.create_cut_plot)

        save_cut_dat = Button(text="Save ASCII",
                              bold=True,
                              background_color=config.kivy_color_button,
                              font_name=config.kivy_font,
                              font_size=config.kivy_font_size_title,
                              color=config.kivy_color_white,
                              size_hint=(0.2, 1),
                              pos_hint={"center_x": 0.5, "center_y": 0.5}
                              )
        save_cut_dat.bind(on_press=self.callback_save_cut_dat)
        self.box15.add_widget(save_cut_dat)

        self.create_cut_plot_mode = ToggleButton(
                                     text='Mode: PyQt',
                                     bold=True,
                                     background_color=config.kivy_color_button,
                                     font_name=config.kivy_font,
                                     font_size=config.kivy_font_size_title,
                                     color=config.kivy_color_white,
                                     size_hint=(0.2, 1),
                                     pos_hint={"center_x": 0.5,
                                               "center_y": 0.5},
                                     halign='center'
                                     )
        self.create_cut_plot_mode.bind(on_press=self.create_plot_mode_callback)
        self.box15.add_widget(self.create_cut_plot_mode)

        contact_info = Label(text='Author: Dr. Dmitrii Potorochin   Email: dmitrii.potorochin@desy.de',
                             font_size=config.kivy_font_size*0.75,
                             color=config.kivy_color_white,
                             font_name=config.kivy_font,
                             size_hint=(1, 1),
                             halign='left', opacity=0.3
                             )
        self.box16.add_widget(contact_info)

        if config.file_type == 'WESPE':
            self.e1.text = "Binning"
            self.e2.text = 'Energy step'
            self.e3.text = field_text('energy_step')
            self.e4.text = 'eV'
            self.e5.text = 'Time step'
            self.e6.text = field_text('time_step')
            self.e7.text = 'ps'

            self.i1.text = "Delay/Energy ROI"
            self.i2.text = 'Energy: OFF'
            self.i4.text = 'eV'
            self.i5.text = 'Delay: OFF'
            self.i7.text = 'ps'

            self.k2.text = 'Time axis'
            self.l4.text = 'ps/eV'
            self.l7.text = 'ps/eV'

            self.i2.bind(on_press=self.callback_i2)
            self.i5.bind(on_press=self.callback_i5)
            self.k2.bind(on_press=self.callback_k2)
        elif config.file_type == 'ALS':
            self.e1.text = "Processor arguments"
            self.e2.text = 'DLD bins'
            self.e3.text = field_text('dld_bins')
            self.e4.text = 'u.'
            self.e5.text = 'Bunch selection'
            self.e6.text = field_text('bunch_selection')
            self.e7.text = 'u.'

            self.i1.text = "Delay/Energy ROI"
            self.i2.text = 'Energy: OFF'
            self.i4.text = 'eV'
            self.i5.text = 'Delay: OFF'
            self.i7.text = 'ps'

            self.k2.text = 'Time axis'
            self.l4.text = 'ps/eV'
            self.l7.text = 'ps/eV'

            self.i2.bind(on_press=self.callback_i2)
            self.i5.bind(on_press=self.callback_i5)
            self.k2.bind(on_press=self.callback_k2)
        elif config.file_type == 'MM':
            self.e1.text = "Binning"
            self.e2.text = 'Dim X step'
            self.e3.text = field_text('dim_x_step')
            self.e4.text = 'a.u.'
            self.e5.text = 'Dim Y step'
            self.e6.text = field_text('dim_y_step')
            self.e7.text = 'a.u.'

            self.i1.text = "Dim X/Dim Y ROI"
            self.i2.text = 'Dim X: OFF'
            self.i4.text = 'a.u.'
            self.i5.text = 'Dim Y: OFF'
            self.i7.text = 'a.u.'

            self.k2.text = 'Dim Y'
            self.l4.text = 'a.u.'
            self.l7.text = 'a.u.'

            self.i2.bind(on_press=self.callback_i2_a)
            self.i5.bind(on_press=self.callback_i5_a)
            self.k2.bind(on_press=self.callback_k2_a)
        else:
            self.e1.text = "Binning"
            self.e2.text = 'Energy step'
            self.e3.text = field_text('energy_step')
            self.e4.text = 'eV'
            self.e5.text = 'Time step'
            self.e6.text = field_text('time_step')
            self.e7.text = 'ps'

            self.i1.text = "Dim X/Dim Y ROI"
            self.i2.text = 'Dim X: OFF'
            self.i4.text = 'a.u.'
            self.i5.text = 'Dim Y: OFF'
            self.i7.text = 'a.u.'

            self.k2.text = 'Dim Y'
            self.l4.text = 'a.u.'
            self.l7.text = 'a.u.'

            self.i2.bind(on_press=self.callback_i2_a)
            self.i5.bind(on_press=self.callback_i5_a)
            self.k2.bind(on_press=self.callback_k2_a)
        self.sync_toggles()

        self.window.add_widget(self.top)
        self.window.add_widget(self.box1)
        self.window.add_widget(self.box2)
        self.window.add_widget(self.box3)
        self.window.add_widget(self.box4)
        if config.file_type in ['WESPE', 'MM', 'ALS']:
            self.window.add_widget(self.box5)
        if config.file_type in ['WESPE', 'MM']:
            self.window.add_widget(self.box6)
        self.window.add_widget(self.box7)
        self.window.add_widget(self.box8)
        self.window.add_widget(self.box9)
        self.window.add_widget(self.box10)
        self.window.add_widget(self.box11)
        self.window.add_widget(self.box12)
        self.window.add_widget(self.box13)
        self.window.add_widget(self.box14)
        self.window.add_widget(self.box15)
        self.window.add_widget(self.box16)

        self.busy = False
        self.job = None
        self.needs_compute = False
        self.reset_save_text = lambda dt: None
        self.remember_fields()
        self.add_hints()
        self.add_checks()
        self.remember_toggles()
        self.refresh_presets()
        Clock.schedule_once(self.check_for_update, 3)
        self.action_buttons = [self.upload_runs, settings_popup,
                               self.create_map, self.create_plot,
                               save_map, self.save_map_format,
                               self.create_cut_plot,
                               self.create_cut_fit_plot, save_cut_dat]

        Window.bind(size=update_font_sizes, children=update_font_sizes)
        Clock.schedule_interval(update_font_sizes, 0.25)
        if sys.platform.startswith('linux'):
            Clock.schedule_interval(process_qt_events, 1 / 30)
        print('***PESdata is running***')

        return self.window

    def check_for_update(self, *args):
        app_dir = os.path.dirname(os.path.abspath(__file__))

        def worker():
            try:
                info = updater.check(app_dir)
            except Exception:
                return
            if info is not None:
                Clock.schedule_once(lambda dt: self.show_update(info, app_dir))

        threading.Thread(target=worker, daemon=True).start()

    def callback_update_app(self, instance):
        if instance.text != 'Update app':
            return
        app_dir = os.path.dirname(os.path.abspath(__file__))
        normal = instance.background_normal
        instance.background_normal = instance.background_down
        instance.text = 'Checking...'

        def finish(info, text):
            instance.background_normal = normal
            if info is not None:
                instance.text = 'Update app'
                self.show_update(info, app_dir)
                return
            instance.text = text
            Clock.schedule_once(
                lambda dt: setattr(instance, 'text', 'Update app'), 2)

        def worker():
            if os.path.isdir(os.path.join(app_dir, '.git')):
                info, text = None, 'Use git pull'
            else:
                try:
                    info = updater.check(app_dir)
                    text = 'Up to date'
                except Exception:
                    info, text = None, 'No connection'
            Clock.schedule_once(lambda dt: finish(info, text))

        threading.Thread(target=worker, daemon=True).start()

    def show_update(self, info, app_dir):
        def label(text, height=1, color=config.kivy_color_white,
                  size=config.kivy_font_size):
            widget = Label(text=text, markup=True, font_name=config.kivy_font,
                           font_size=size, color=color, halign='left',
                           valign='middle', size_hint=(1, height))
            widget.bind(size=lambda w, value: setattr(w, 'text_size', value))
            return widget

        def button(text):
            return Button(text=text, bold=True,
                          background_color=config.kivy_color_button,
                          font_name=config.kivy_font,
                          font_size=config.kivy_font_size_title,
                          color=config.kivy_color_white, size_hint=(0.5, 1))

        grey = (0.7, 0.7, 0.7, 1)
        latest = info['latest']
        date = '.'.join(reversed(latest['date'].split('-')))
        content = BoxLayout(orientation='vertical', padding=20, spacing=12)
        content.add_widget(label('A new version of PESdata is available '
                                 'on GitHub.', 1.2,
                                 size=config.kivy_font_size_title))
        content.add_widget(label(f"[b]Latest change[/b]  ({date}, "
                                 f"{latest['author']})", 0.8,
                                 color=config.kivy_color_title))
        content.add_widget(label(latest['message'], 0.8))
        if info['ahead'] and info['ahead'] > 1:
            content.add_widget(label(f"{info['ahead']} new commits since "
                                     "your version", 0.8, grey))
        missing = sum(info['missing'], [])
        if missing:
            content.add_widget(label('New packages will be installed: '
                                     + ', '.join(missing)
                                     + ' (this can take a few minutes)',
                                     0.8, grey))
        if info['modified']:
            content.add_widget(label('You changed '
                                     + ' and '.join(info['modified'])
                                     + ' since the last update.',
                                     0.8, (1, 0.7, 0.3, 1)))
        content.add_widget(label('Your settings and data are not changed. '
                                 'The old files are kept in the backup '
                                 'folder.', 1, grey))
        status = label('', 0.8, grey)
        content.add_widget(status)
        row = BoxLayout(size_hint=(1, 1.1), spacing=12)
        update = button('Update')
        later = button('Later')
        row.add_widget(update)
        row.add_widget(later)
        content.add_widget(row)
        popup = Popup(title='Update available', content=content,
                      title_font=config.kivy_font,
                      title_size=config.kivy_font_size_title,
                      size_hint=(0.6, 0.6), auto_dismiss=False)
        later.bind(on_press=popup.dismiss)

        def finish(backup, error):
            content.clear_widgets()
            if error is None:
                popup.title = 'Update finished'
                content.add_widget(label('PESdata was updated.', 1,
                                         size=config.kivy_font_size_title))
                content.add_widget(label('Please close PESdata and start it '
                                         'again to use the new version.'))
                content.add_widget(label('Old files: '
                                         + os.path.relpath(backup, app_dir),
                                         1, grey))
            else:
                popup.title = 'Update failed'
                content.add_widget(label('The update did not finish:', 1,
                                         size=config.kivy_font_size_title))
                content.add_widget(label(str(error)))
                content.add_widget(label('Your PESdata files were not '
                                         'replaced.', 1, grey))
            close = button('OK')
            close.size_hint = (1, 1)
            close.bind(on_press=popup.dismiss)
            content.add_widget(close)

        def start(instance):
            update.background_normal = update.background_down
            update.text = 'Updating...'
            update.unbind(on_press=start)
            later.disabled = True

            def progress(text):
                Clock.schedule_once(lambda dt: setattr(status, 'text', text))

            def worker():
                try:
                    backup = updater.apply_update(app_dir, info, progress)
                    error = None
                except Exception as err:
                    backup, error = None, err
                Clock.schedule_once(lambda dt: finish(backup, error))

            threading.Thread(target=worker, daemon=True).start()

        update.bind(on_press=start)
        popup.open()

    def add_checks(self):
        def step(index):
            def check(text):
                label = (self.e2 if index == 0 else self.e5).text
                if label == 'DLD bins':
                    return None if numbers(text, 1, True, True) else \
                        'Expected a whole number like 1500'
                if label == 'Bunch selection':
                    values = numbers(text, integer=True)
                    return None if values and len(values) <= 2 else \
                        'Expected a bunch number like 4 or a range like 1,10'
                return check_step(text)
            return check

        self.checks = {self.directory_input: check_folder,
                       self.run_numbers_input: check_runs,
                       self.d3: check_number,
                       self.e3: step(0),
                       self.e6: step(1),
                       self.e9: check_step,
                       self.f3: check_macrobunch,
                       self.f6: check_custom_filter,
                       self.hist_mode: check_dims,
                       self.h6: check_number,
                       self.i3: check_range,
                       self.i6: check_range,
                       self.l3: check_positions,
                       self.l6: check_widths}
        for field, check in self.checks.items():
            self.watch_field(field, check)
        for label in (self.e2, self.e5):
            label.bind(text=lambda *args: [self.check_field(f, c) for f, c
                                           in self.checks.items()])

    def watch_field(self, field, check):
        field.normal_color = list(field.background_color)
        field.bind(text=lambda w, text: self.check_field(field, check))
        self.check_field(field, check)

    def check_field(self, field, check):
        try:
            error = check(field.text)
        except Exception:
            error = None
        if error:
            self.hint.errors[field] = error
            field.background_color = (1, 0.72, 0.72, 1)
        else:
            self.hint.errors.pop(field, None)
            field.background_color = getattr(field, 'normal_color',
                                             (1, 1, 1, 1))
        if field not in self.hint.texts:
            self.hint.add(field, '')

    def add_hints(self):
        self.hint = HoverHint()
        step_1 = {'DLD bins': 'Approximate number of DLD time bins, e.g. 1500',
                  'Dim X step': 'Bin size along X, e.g. 0.05\n'
                                '0.001 = one pixel or TOF unit'}
        step_2 = {'Bunch selection': 'Bunch number, or first,last bunches '
                                     'to sum\ne.g. 4 or 1,10',
                  'Dim Y step': 'Bin size along Y, e.g. 0.1\n'
                                '0.001 = one pixel or TOF unit'}
        hints = {
            self.calib_btn: 'Energy calibration (TOF to binding energy)\n'
                            'The yellow dot shows that it is applied',
            self.directory_input: 'Folder with the run files\n'
                                  'Click the folder icon to browse',
            self.run_numbers_input: 'Run numbers separated by commas, '
                                    'e.g. 37378,37379\n'
                                    'Click the list icon to pick runs',
            self.d3: 'Time zero as a delay stage value, e.g. 1328.2\n'
                     'Used when T0 is ON',
            self.h6: 'Difference plot reference: average of all rows\n'
                     'below this delay (T0 ON) or above this delay stage\n'
                     'value (T0 OFF), subtracted from every row\n'
                     'Used when Diff is ON',
            self.e3: lambda: step_1.get(self.e2.text,
                                        'Energy bin size in eV, e.g. 0.05'),
            self.e6: lambda: step_2.get(self.e5.text,
                                        'Delay bin size in ps, e.g. 0.1'),
            self.e9: 'Bin size along Z, e.g. 0.1\n'
                     '100 or more sets the number of slices instead',
            self.f3: 'MacroBunch ID range in %, e.g. 0,80\n'
                     'Used when MacroB is ON',
            self.f6: 'key,min,max; separate filters with ;\n'
                     'e.g. x,0.4,0.9;t,4.46,4.48\n'
                     'Keys: x, y, t, d, b, mono, bam\n'
                     'Used when Custom is ON',
            self.hist_mode: 'Letters for X, Y (and Z for 3D), e.g. td or xyt\n'
                            'x, y: pixels, t: TOF, d: delay, b: bunch ID,\n'
                            'm: macrobunch (train) ID from the first train',
            self.i3: lambda: f'{self.i2.text.split(":")[0]} range: min,max, '
                             'e.g. 200,206\nUsed when the switch is ON',
            self.i6: lambda: f'{self.i5.text.split(":")[0]} range: min,max, '
                             'e.g. -0.5,4\nUsed when the switch is ON',
            self.l3: 'Slice positions separated by commas, e.g. -0.5,1\n'
                     'Keywords: Main, SB,hv, cci, cc, ccp, cct\n'
                     'cci,value: reference = rows below the delay (T0 ON)\n'
                     'or above the delay stage value (T0 OFF)\n'
                     'max,top%,start,end,shift: peak position for every Y\n'
                     '(average of the top %, range moves by shift per row)\n'
                     'With Add map: drag a slice on the map to move it,\n'
                     'right-drag to tilt it',
            self.l6: 'Slice widths separated by commas\n'
                     'One value applies to all slices'}
        hints[self.preset_spinner] = ('Presets: all main-window fields and '
                                      'switches\n(except folder and run '
                                      'numbers) for this module.\n'
                                      'Choose one to load it, Manage… to '
                                      'save, rename or delete')
        for widget, text in hints.items():
            self.hint.add(widget, text)

    def remember_fields(self):
        fields = {self.directory_input: 'file_dir',
                  self.run_numbers_input: 'run_numbers',
                  self.d3: 't_zero',
                  self.e3: 0,
                  self.e6: 1,
                  self.e9: 'dim_z_step',
                  self.f3: 'macrobunch_range',
                  self.f6: 'custom_filter',
                  self.hist_mode: 'hist_dims',
                  self.h6: 'dif_below',
                  self.i3: 'en_ROI',
                  self.i6: 't_ROI',
                  self.l3: 'cut_pos',
                  self.l6: 'cut_width'}
        for field, key in fields.items():
            field.bind(text=partial(self.store_field, key))

    def remember_toggles(self):
        self.apply_toggle_states(read_config().get('toggles', {}))
        for name in TOGGLE_NAMES:
            getattr(self, name).bind(state=partial(self.store_toggle, name))

    def apply_toggle_states(self, stored):
        for name in TOGGLE_NAMES:
            state = stored.get(name)
            if state in ('down', 'normal'):
                toggle = getattr(self, name)
                toggle.state = state
                if state == 'down' and toggle.group:
                    for other in toggle.get_widgets(toggle.group):
                        if other is not toggle:
                            other.state = 'normal'
        for callback in (self.callback_DLD, self.callback_d2,
                         self.callback_f2, self.callback_f5,
                         self.callback_j2, self.callback_j3,
                         self.callback_j4, self.callback_k3,
                         self.callback_k4, self.callback_k5,
                         self.callback_k6, self.callback_k7,
                         self.create_plot_mode_callback):
            callback(None)
        self.sync_toggles()

    def build_preset_spinner(self):
        spinner = format_spinner(PRESET_NONE, [PRESET_MANAGE])
        spinner.size_hint = (0.13, 1)
        spinner.bold = False
        spinner.font_size = config.kivy_font_size
        spinner.shorten = True
        spinner.shorten_from = 'right'
        spinner.halign = 'center'
        self.preset_quiet = False

        def option(**kwargs):
            widget = SpinnerOption(font_name=config.kivy_font,
                                   font_size=config.kivy_font_size,
                                   color=config.kivy_color_white,
                                   background_color=config.kivy_color_button,
                                   shorten=True, shorten_from='right',
                                   halign='center', **kwargs)
            widget.bind(size=lambda w, v: setattr(w, 'text_size',
                                                  (w.width - 16, None)))
            if widget.text == PRESET_MANAGE:
                widget.italic = True
                widget.background_color = (0.45, 0.45, 0.45, 1)
            elif widget.text == spinner.text:
                widget.background_color = (0.2, 0.75, 1, 1)
            return widget

        def fit(*args):
            spinner.text_size = (max(10, spinner.width - spinner.padding[0]
                                     - spinner.padding[2]), None)
            drop.width = spinner.width * 1.45

        def align(*args):
            if spinner.is_open:
                Clock.schedule_once(
                    lambda dt: setattr(drop, 'right', spinner.right), 0)

        spinner.option_cls = option
        drop = spinner._dropdown
        drop.auto_width = False
        spinner.bind(size=fit, padding=fit, is_open=align)
        drop.bind(on_select=lambda w, value: self.preset_selected(spinner,
                                                                  value))
        self.preset_spinner = spinner

    def set_preset_text(self, text):
        self.preset_quiet = True
        self.preset_spinner.text = text
        self.preset_quiet = False

    def refresh_presets(self):
        module = read_config().get('file_type')
        store = read_presets()
        names = preset_names(store, module)
        active = store['active'].get(module)
        text = active if active in names else PRESET_NONE
        self.preset_quiet = True
        self.preset_spinner.text = text
        self.preset_spinner.values = []
        self.preset_spinner.values = names + [PRESET_MANAGE]
        self.preset_quiet = False

    def preset_selected(self, spinner, text):
        if self.preset_quiet:
            return
        if text == PRESET_MANAGE:
            self.show_presets()
        elif text != PRESET_NONE:
            self.load_preset(text)
        Clock.schedule_once(lambda dt: self.refresh_presets(), 0)

    def preset_snapshot(self):
        module = read_config().get('file_type')
        data = {'saved': datetime.now().strftime('%d.%m.%Y %H:%M'),
                'fields': {n: getattr(self, n).text for n in PRESET_FIELDS},
                'toggles': {n: getattr(self, n).state for n in TOGGLE_NAMES},
                'labels': {n: getattr(self, n).text
                           for n in TOGGLE_NAMES + PRESET_LABELS},
                'spinners': {n: getattr(self, n).text
                             for n in PRESET_SPINNERS}}
        if module == 'MM':
            store = read_calibrations()
            data['calibration'] = {'active': store['active'],
                                   'enabled': bool(store.get('enabled'))}
        return data

    def apply_preset(self, data):
        self.apply_toggle_states(data.get('toggles', {}))
        for name, value in data.get('spinners', {}).items():
            widget = getattr(self, name, None)
            if name in PRESET_SPINNERS and value in widget.values:
                widget.text = value
        fields = data.get('fields', {})
        for name in PRESET_FIELDS:
            if name in fields:
                getattr(self, name).text = str(fields[name])
        calib = data.get('calibration')
        if read_config().get('file_type') == 'MM' and isinstance(calib, dict):
            store = read_calibrations()
            if calib.get('active') in store['calibrations']:
                store['active'] = calib['active']
                store['enabled'] = bool(calib.get('enabled'))
                write_calibrations(store)
            else:
                print(f'!!! Energy calibration "{calib.get("active")}" of '
                      'this preset does not exist anymore - the calibration '
                      'was not changed !!!')
            self.update_calib_dot()

    def load_preset(self, name):
        if self.busy:
            self.refresh_presets()
            print('Please wait until the current job has finished before '
                  'loading a preset.')
            return
        module = read_config().get('file_type')
        store = read_presets()
        data = store['modules'].get(module, {}).get(name)
        if data is None:
            self.refresh_presets()
            return
        try:
            self.apply_preset(data)
        except Exception as err:
            report_error(f'Preset "{name}" could not be loaded.', err)
        store['active'][module] = name
        write_presets(store)
        self.refresh_presets()
        print(f'***Preset "{name}" loaded***')

    def show_presets(self):
        module = read_config().get('file_type')
        fs = config.kivy_font_size
        rh = fs*1.75*font_scale()
        font = config.kivy_font
        grey = (0.75, 0.75, 0.75, 1)
        store = read_presets()
        selected = [store['active'].get(module)]

        def shade(widget, rgba):
            with widget.canvas.before:
                Color(*rgba)
                rect = Rectangle(pos=widget.pos, size=widget.size)
            widget.bind(pos=lambda w, v: setattr(rect, 'pos', v),
                        size=lambda w, v: setattr(rect, 'size', v))
            return widget

        def label(text, color=config.kivy_color_white, halign='left', **kw):
            kw.setdefault('font_size', fs)
            kw.setdefault('valign', 'middle')
            kw.setdefault('shorten', True)
            widget = Label(text=text, color=color, markup=True,
                           font_name=font, halign=halign,
                           shorten_from='right', **kw)
            widget.bind(size=lambda w, v: setattr(w, 'text_size', v))
            return widget

        def button(text, callback, width=1, color=config.kivy_color_button):
            widget = Button(text=text, bold=True, font_name=font,
                            font_size=fs, background_color=color,
                            size_hint_x=width)
            widget.bind(on_release=lambda *a: callback())
            return widget

        def escape(text):
            return (str(text).replace('&', '&amp;').replace('[', '&bl;')
                    .replace(']', '&br;'))

        def presets():
            return store['modules'].setdefault(module, {})

        root = BoxLayout(orientation='vertical', spacing=12, padding=6)
        body = BoxLayout(spacing=16)
        left = shade(BoxLayout(orientation='vertical', padding=8, spacing=6,
                               size_hint_x=0.42), (0.2, 0.2, 0.2, 1))
        left.add_widget(label(f'[b]Presets for {module}[/b]',
                              config.kivy_color_title, size_hint_y=None,
                              height=rh*0.9))
        grid = GridLayout(cols=1, spacing=6, size_hint_y=None)
        grid.bind(minimum_height=grid.setter('height'))
        scroll = ScrollView(do_scroll_x=False)
        scroll.add_widget(grid)
        left.add_widget(scroll)
        right = shade(BoxLayout(orientation='vertical', padding=8, spacing=4,
                                size_hint_x=0.58), (0.2, 0.2, 0.2, 1))
        body.add_widget(left)
        body.add_widget(right)
        root.add_widget(body)
        status = label('', grey, size_hint_y=None, height=rh*0.7,
                       font_size=fs*0.85)
        root.add_widget(status)
        bar = BoxLayout(size_hint_y=None, height=rh, spacing=8)
        name_field = TextInput(text=selected[0] or '', multiline=False,
                               font_name=font, font_size=fs,
                               size_hint_x=0.3, write_tab=False)
        bar.add_widget(name_field)
        bottom = BoxLayout(size_hint_y=None, height=rh*1.1, spacing=8)
        popup = Popup(title='Presets', content=root, size_hint=(0.75, 0.7),
                      title_font=font, title_size=config.kivy_font_size_title)

        def say(text, color=grey):
            status.color = color
            status.text = text

        def show(name):
            right.clear_widgets()
            data = presets().get(name)
            if data is None:
                right.add_widget(label(
                    'No preset selected.\nType a name and press '
                    '"Save as new" to store the current main window.',
                    grey, valign='top', shorten=False))
                return
            right.add_widget(label(
                f'[b]{escape(name)}[/b]   [color=bbbbbb]saved '
                f'{data.get("saved", "")}[/color]', config.kivy_color_title,
                size_hint_y=None, height=rh*0.9))
            for key, value in preset_summary(data, module):
                row = BoxLayout(size_hint_y=None, height=rh*0.82)
                row.add_widget(label(key, grey, size_hint_x=0.28))
                row.add_widget(label(escape(value), size_hint_x=0.72))
                right.add_widget(row)
            right.add_widget(Widget())

        def select(name):
            selected[0] = name
            name_field.text = name or ''
            for row in grid.children:
                if hasattr(row, 'preset'):
                    row.state = 'down' if row.preset == name else 'normal'
            show(name)

        def rebuild(name=None):
            grid.clear_widgets()
            names = preset_names(store, module)
            if name not in names:
                name = names[0] if names else None
            for n in names:
                row = ToggleButton(state='normal', size_hint_y=None,
                                   height=rh, font_name=font, font_size=fs)
                row.preset = n
                inner = BoxLayout(padding=(12, 0))
                inner.add_widget(label(escape(n), size_hint_x=0.62))
                inner.add_widget(label(presets()[n].get('saved', '')[:10],
                                       grey, 'right', size_hint_x=0.38,
                                       font_size=fs*0.8))
                row.add_widget(inner)
                row.bind(pos=lambda w, v, i=inner: setattr(i, 'pos', v),
                         size=lambda w, v, i=inner: setattr(i, 'size', v))
                row.bind(on_release=lambda w: select(w.preset))
                grid.add_widget(row)
            if not names:
                grid.add_widget(label('No presets yet', grey,
                                      size_hint_y=None, height=rh))
            select(name)

        def save():
            write_presets(store)
            self.refresh_presets()

        def valid(name):
            if not name or name in (PRESET_MANAGE, PRESET_NONE):
                say('Please type a name for the preset.', (1, 0.65, 0.25, 1))
                return False
            if name in presets():
                say(f'"{name}" already exists. Use Update to overwrite it.',
                    (1, 0.65, 0.25, 1))
                return False
            return True

        def save_new():
            name = name_field.text.strip()
            if not valid(name):
                return
            presets()[name] = self.preset_snapshot()
            store['active'][module] = name
            save()
            rebuild(name)
            say(f'Saved "{name}".')

        def update():
            name = selected[0]
            if name is None:
                say('Select a preset to update.', (1, 0.65, 0.25, 1))
                return
            presets()[name] = self.preset_snapshot()
            store['active'][module] = name
            save()
            rebuild(name)
            say(f'Updated "{name}" with the current main window.')

        def rename():
            old, name = selected[0], name_field.text.strip()
            if old is None:
                say('Select a preset to rename.', (1, 0.65, 0.25, 1))
                return
            if name == old or not valid(name):
                return
            presets()[name] = presets().pop(old)
            if store['active'].get(module) == old:
                store['active'][module] = name
            save()
            rebuild(name)
            say(f'Renamed "{old}" to "{name}".')

        def delete():
            name = selected[0]
            if name is None:
                return
            presets().pop(name, None)
            if store['active'].get(module) == name:
                store['active'].pop(module, None)
            save()
            rebuild()
            say(f'Deleted "{name}".')

        def confirm_delete():
            if selected[0] is None:
                say('Select a preset to delete.', (1, 0.65, 0.25, 1))
                return
            box = BoxLayout(orientation='vertical', spacing=10, padding=8)
            ask = Popup(title='Delete preset', content=box,
                        size_hint=(0.45, 0.3), title_font=font,
                        title_size=config.kivy_font_size_title)
            box.add_widget(label(f'Delete "{escape(selected[0])}"?\n'
                                 '[color=999999]This cannot be undone.'
                                 '[/color]', halign='center', shorten=False))
            row = BoxLayout(size_hint_y=None, height=rh*1.25, spacing=10)
            row.add_widget(button('Cancel', ask.dismiss))

            def yes():
                ask.dismiss()
                delete()

            row.add_widget(button('Delete', yes, color=(0.75, 0.25, 0.25, 1)))
            box.add_widget(row)
            ask.open()

        def load():
            if selected[0] is None:
                say('Select a preset to load.', (1, 0.65, 0.25, 1))
                return
            popup.dismiss()
            self.load_preset(selected[0])

        for text, callback in [('Save as new', save_new), ('Update', update),
                               ('Rename', rename),
                               ('Delete', confirm_delete)]:
            bar.add_widget(button(text, callback, 0.175))
        root.add_widget(bar)
        bottom.add_widget(button('Load', load, 0.5))
        bottom.add_widget(button('Close', popup.dismiss, 0.5))
        root.add_widget(bottom)
        rebuild(selected[0])
        popup.open()

    def store_toggle(self, name, toggle, state):
        stored = read_config()
        toggles = stored.setdefault('toggles', {})
        if toggles.get(name) == state:
            return
        toggles[name] = state
        with open('packages/config.json', 'w') as json_file:
            json.dump(stored, json_file)
        if isinstance(getattr(self, 'config', None), dict):
            self.config['toggles'] = dict(toggles)

    def store_field(self, key, field, text):
        stored = read_config()
        if isinstance(key, int):
            key = step_keys(stored.get('file_type'))[key]
        elif key == 'dif_below':
            key = dif_key(stored.get('file_type'), self.h2.state == 'down')
        if stored.get(key) == text:
            return
        stored[key] = text
        with open('packages/config.json', 'w') as json_file:
            json.dump(stored, json_file)
        if isinstance(getattr(self, 'config', None), dict):
            self.config[key] = text

    def on_stop(self):
        Window.unbind(size=update_font_sizes, children=update_font_sizes)
        Clock.unschedule(update_font_sizes)
        Clock.unschedule(process_qt_events)

    def run_in_background(self, button, busy_text, idle_text, work, done,
                          error_text, cancel='abandon', background=True):
        self.busy = True
        self.busy_button = button
        self.cancel_mode = cancel
        self.cancel_event = threading.Event()
        job = object()
        self.job = job
        for b in self.action_buttons:
            if b is not button:
                b.disabled = True
        normal = button.background_normal
        button.background_normal = button.background_down
        start = monotonic()

        def tick(dt):
            seconds = round(monotonic() - start)
            if self.cancel_event.is_set():
                button.text = f'Cancelling after the current run... {seconds} s'
            else:
                button.text = f'{busy_text} {seconds} s - click to cancel'

        def finish(result, failed):
            if self.job is not job:
                return
            self.job = None
            ticker.cancel()
            for b in self.action_buttons:
                b.disabled = False
            button.background_normal = normal
            button.text = idle_text
            self.busy = False
            if isinstance(failed, JobCancelled):
                print(f'{idle_text}: cancelled.')
            elif not failed:
                try:
                    done(result)
                except Exception as err:
                    report_error(error_text, err)

        def worker():
            try:
                result = work()
            except JobCancelled as err:
                Clock.schedule_once(lambda dt, e=err: finish(None, e))
                return
            except Exception as err:
                if self.job is job:
                    report_error(error_text, err)
                Clock.schedule_once(lambda dt: finish(None, True))
                return
            Clock.schedule_once(lambda dt: finish(result, False))

        self.finish_job = finish
        tick(0)
        ticker = Clock.schedule_interval(tick, 1)
        if background:
            threading.Thread(target=worker, daemon=True).start()
        else:
            worker()

    def cancel_job(self):
        if self.cancel_mode == 'abandon':
            self.finish_job(None, JobCancelled())
        else:
            self.cancel_event.set()
            self.busy_button.text = 'Cancelling after the current run...'

    def check_cancel(self):
        if self.cancel_event.is_set():
            raise JobCancelled()

    def histogram_outdated(self, button=None, text=None):
        if not self.needs_compute:
            return False
        print('The last histogram computation did not finish '
              '(cancelled or failed). Please run "Compute histogram" first.')
        if button is not None:
            button.text = text
        return True

    def update_calib_button(self, file_type):
        for box, widgets in [(self.box1, [self.calib_pad]),
                             (self.box2, [self.calib_gap, self.calib_btn])]:
            for widget in widgets:
                if widget.parent is box:
                    box.remove_widget(widget)
        if file_type == 'MM':
            self.box1.add_widget(self.calib_pad)
            self.box2.add_widget(self.calib_gap)
            self.box2.add_widget(self.calib_btn)
        self.update_calib_dot()

    def update_calib_dot(self):
        self.calib_dot_color.a = 1 if active_calibration() else 0

    def show_calibration(self):
        store = read_calibrations()
        current = [store['active']]
        cal = calibration_entry(store, current[0])
        cal['error'] = None
        scale = font_scale()
        fs = config.kivy_font_size
        rh = fs*1.75*scale
        grey = (0.75, 0.75, 0.75, 1)
        font = config.kivy_font
        rows = []
        pending = []
        building = True

        def shade(widget, rgba):
            with widget.canvas.before:
                color = Color(*rgba)
                rect = Rectangle(pos=widget.pos, size=widget.size)
            widget.bind(pos=lambda w, v: setattr(rect, 'pos', v),
                        size=lambda w, v: setattr(rect, 'size', v))
            widget.shade_color = color
            return widget

        def label(text, color=config.kivy_color_white, halign='center',
                  **kw):
            kw.setdefault('font_size', fs)
            widget = Label(text=text, color=color, markup=True,
                           font_name=font, halign=halign, valign='middle',
                           **kw)
            widget.bind(size=lambda w, v: setattr(w, 'text_size', v))
            return widget

        def field(text, width=1):
            widget = TextInput(text=str(text), multiline=False,
                               font_name=font, font_size=fs,
                               size_hint_x=width, write_tab=False)
            widget.bind(text=lambda *a: changed())
            return widget

        def button(text, callback, color=config.kivy_color_button, **kw):
            widget = Button(text=text, bold=True, font_name=font,
                            font_size=kw.pop('font_size', fs),
                            background_color=color, **kw)
            widget.bind(on_release=lambda *a: callback())
            return widget

        def title(text):
            return label(f'[b]{text}[/b]', config.kivy_color_title, 'left',
                         size_hint_y=None, height=rh*0.9)

        def number(text):
            try:
                return float(str(text).strip())
            except ValueError:
                return None

        root = BoxLayout(orientation='vertical', spacing=12, padding=6)
        body = BoxLayout(spacing=16)
        left = BoxLayout(orientation='vertical', spacing=10, size_hint_x=0.5)

        select_row = BoxLayout(size_hint_y=None, height=rh, spacing=8)
        selector = format_spinner(current[0], list(store['calibrations']))
        selector.size_hint = (0.4, 1)
        selector.font_size = fs
        name_field = TextInput(text=current[0], multiline=False,
                               font_name=font, font_size=fs,
                               size_hint_x=0.32, write_tab=False)
        select_row.add_widget(selector)
        select_row.add_widget(name_field)
        left.add_widget(select_row)

        card = shade(BoxLayout(orientation='vertical', padding=8, spacing=6),
                     (0.2, 0.2, 0.2, 1))
        card.add_widget(title('Calibration points'))
        head = GridLayout(cols=4, size_hint_y=None, height=rh, spacing=4)
        card.add_widget(head)
        grid = GridLayout(cols=4, size_hint_y=None, spacing=4,
                          row_default_height=rh, row_force_default=True)
        grid.bind(minimum_height=grid.setter('height'))
        scroll = ScrollView(do_scroll_x=False)
        scroll.add_widget(grid)
        card.add_widget(scroll)

        def columns():
            if peak2_btn.state == 'down':
                return [('bias', 'Bias (V)', 0.21), ('tof', 'TOF 1 (bins)', 0.22),
                        ('tof2', 'TOF 2 (bins)', 0.22),
                        ('be', 'Expected BE (eV)', 0.27), ('remove', '', 0.08)]
            return [('bias', 'Bias (V)', 0.3), ('tof', 'TOF (bins)', 0.3),
                    ('be', 'Expected BE (eV)', 0.32), ('remove', '', 0.08)]

        def relayout():
            cols = columns()
            head.clear_widgets()
            head.cols = grid.cols = len(cols)
            for key, text, width in cols:
                head.add_widget(shade(label(f'[b]{text}[/b]', grey,
                                            size_hint_x=width),
                                      (0.26, 0.26, 0.26, 1)))
            grid.clear_widgets()
            for row in rows:
                for key, text, width in cols:
                    row[key].size_hint_x = width
                    grid.add_widget(row[key])

        def add_row(bias='', tof='', tof2=''):
            row = {'bias': field(bias, 0.3), 'tof': field(tof, 0.3),
                   'tof2': field(tof2, 0.22),
                   'be': shade(label('', size_hint_x=0.32),
                               (0.16, 0.16, 0.16, 1))}
            row['remove'] = button('-', lambda: remove_row(row),
                                   (0.75, 0.25, 0.25, 1), size_hint_x=0.08,
                                   font_size=config.kivy_font_size_title)
            for key, text, width in columns():
                row[key].size_hint_x = width
                grid.add_widget(row[key])
            rows.append(row)
            changed()

        def remove_row(row):
            for key in ['bias', 'tof', 'tof2', 'be', 'remove']:
                grid.remove_widget(row[key])
            rows.remove(row)
            changed()

        add_box = BoxLayout(size_hint_y=None, height=rh, spacing=8)
        add_box.add_widget(button('+  Add point', add_row, size_hint_x=0.34))
        add_box.add_widget(button('Import .dat', lambda: import_dat(),
                                  size_hint_x=0.3))
        from_run_btn = button('Add from run', lambda: from_run(),
                              size_hint_x=0.36)
        add_box.add_widget(from_run_btn)
        card.add_widget(add_box)
        left.add_widget(card)

        ref_card = shade(BoxLayout(orientation='vertical', size_hint_y=None,
                                   height=rh*2.9 + 28, padding=8, spacing=6),
                         (0.2, 0.2, 0.2, 1))
        ref_card.add_widget(title('Reference peak'))
        ref_row = BoxLayout(size_hint_y=None, height=rh, spacing=8)
        ref_be = field(cal.get('ref_be', ''), 0.25)
        ref_bias = field(cal.get('ref_bias', ''), 0.25)
        for widget in [label('BE', grey, size_hint_x=0.1), ref_be,
                       label('eV', size_hint_x=0.1),
                       label('at bias', grey, size_hint_x=0.2), ref_bias,
                       label('V', size_hint_x=0.1)]:
            ref_row.add_widget(widget)
        ref_card.add_widget(ref_row)
        peak2_row = BoxLayout(size_hint_y=None, height=rh, spacing=8)
        peak2_btn = ToggleButton(text='2nd peak', font_name=font,
                                 font_size=fs, size_hint_x=0.35,
                                 state='down' if cal.get('peak2')
                                 else 'normal')
        add_state_circle(peak2_btn)
        peak2_offset = field(cal.get('peak2_offset', '3.7'), 0.25)
        for widget in [peak2_btn,
                       label('at reference +', grey, size_hint_x=0.3),
                       peak2_offset, label('eV', size_hint_x=0.1)]:
            peak2_row.add_widget(widget)
        ref_card.add_widget(peak2_row)
        left.add_widget(ref_card)

        def toggle_peak2(*args):
            relayout()
            changed()

        peak2_btn.bind(state=toggle_peak2)

        advanced = {key: field(cal.get(key, CALIB_DEFAULTS[key]), 0.45)
                    for key, name in CALIB_ADVANCED}
        adv_box = shade(BoxLayout(orientation='vertical', padding=8,
                                  spacing=6), (0.2, 0.2, 0.2, 1))
        adv_box.add_widget(title('Advanced settings'))
        adv_grid = GridLayout(cols=2, spacing=(8, 4), size_hint_y=None,
                              row_default_height=rh, row_force_default=True,
                              height=len(CALIB_ADVANCED)*(rh + 4))
        for key, name in CALIB_ADVANCED:
            adv_grid.add_widget(label(name, grey, 'left', size_hint_x=0.55))
            adv_grid.add_widget(advanced[key])
        adv_box.add_widget(adv_grid)
        adv_box.add_widget(Widget())

        def adv_text():
            arrow = 'v' if adv_box.parent else '>'
            return (f"Advanced:  binwidth {advanced['binwidth'].text},  "
                    f"binning {advanced['binning'].text},  "
                    f"sign {advanced['sign'].text}   [b]{arrow}[/b]")

        def toggle_advanced():
            old, new = (adv_box, card) if adv_box.parent else (card, adv_box)
            left.remove_widget(old)
            left.add_widget(new, index=len(left.children))
            adv_toggle.text = adv_text()

        adv_toggle = Button(text='', markup=True, font_name=font,
                            font_size=fs*0.9, size_hint_y=None, height=rh)
        adv_toggle.bind(on_release=lambda *a: toggle_advanced())
        left.add_widget(adv_toggle)

        right = BoxLayout(orientation='vertical', spacing=10, size_hint_x=0.5)
        plot_box = shade(BoxLayout(padding=6), (1, 1, 1, 1))
        plot_image = Image()
        if 'fit_mode' in plot_image.properties():
            plot_image.fit_mode = 'contain'
        else:
            plot_image.allow_stretch = True
        plot_box.add_widget(plot_image)
        right.add_widget(plot_box)
        result_card = shade(BoxLayout(orientation='vertical',
                                      size_hint_y=None, height=rh*5.6,
                                      padding=8, spacing=4),
                            (0.2, 0.2, 0.2, 1))
        result_top = BoxLayout(size_hint_y=None, height=rh*0.9)
        result_top.add_widget(title('Fit result'))

        def copy_result():
            Clipboard.copy(calibration_text(state()))
            copy_btn.text = 'Copied'
            Clock.schedule_once(lambda dt: setattr(copy_btn, 'text', 'Copy'),
                                1.5)

        copy_btn = button('Copy', copy_result, size_hint=(None, None),
                          width=rh*2.7, height=rh*0.85,
                          pos_hint={'center_y': 0.5}, font_size=fs*0.9)
        result_top.add_widget(copy_btn)
        result_card.add_widget(result_top)
        result_grid = GridLayout(cols=3, spacing=(10, 2))
        result_card.add_widget(result_grid)
        right.add_widget(result_card)
        body.add_widget(left)
        body.add_widget(right)
        root.add_widget(body)

        def expected(bias):
            be, b0 = number(ref_be.text), number(ref_bias.text)
            if be is None or b0 is None or bias is None:
                return None
            return be + (bias - b0)

        def points():
            found = []
            shift = number(peak2_offset.text)
            for row in rows:
                b = number(row['bias'].text)
                if b is None:
                    continue
                t = number(row['tof'].text)
                if t is not None:
                    found.append((b, t, 1, expected(b)))
                t = number(row['tof2'].text)
                if peak2_btn.state == 'down' and t is not None:
                    be = expected(b)
                    found.append((b, t, 2, None if be is None or shift is None
                                  else be + shift))
            return found

        def state():
            data = {key: value for key, value in cal.items()
                    if key not in ('error', 'name')}
            data['points'] = [[row['bias'].text.strip(),
                               row['tof'].text.strip(),
                               row['tof2'].text.strip()] for row in rows]
            data['peak2'] = peak2_btn.state == 'down'
            data['peak2_offset'] = peak2_offset.text.strip()
            data['ref_be'] = ref_be.text.strip()
            data['ref_bias'] = ref_bias.text.strip()
            for key in advanced:
                data[key] = advanced[key].text.strip()
            return data

        def store_current():
            store['calibrations'][current[0]] = state()
            store['active'] = current[0]
            store['enabled'] = apply_box.active
            write_calibrations(store)
            self.update_calib_dot()

        def switch(name):
            if name not in store['calibrations']:
                return
            for event in pending:
                event.cancel()
            pending.clear()
            store_current()
            current[0] = name
            cal.clear()
            cal.update(calibration_entry(store, name))
            cal['error'] = None
            selector.values = list(store['calibrations'])
            selector.text = name
            name_field.text = name
            fill(cal)
            if cal.get('result') is None and apply_box.active:
                apply_box.active = False
            show_result()
            draw_plot()
            store_current()

        def new_calibration():
            store_current()
            name = new_calibration_name(store)
            entry = dict(CALIB_DEFAULTS)
            for key, label_text in CALIB_ADVANCED:
                entry[key] = advanced[key].text.strip()
            store['calibrations'][name] = entry
            switch(name)

        def delete_calibration():
            for event in pending:
                event.cancel()
            pending.clear()
            del store['calibrations'][current[0]]
            if not store['calibrations']:
                store['calibrations']['Calibration 1'] = dict(CALIB_DEFAULTS)
            name = next(iter(store['calibrations']))
            current[0] = name
            cal.clear()
            cal.update(calibration_entry(store, name))
            cal['error'] = None
            selector.values = list(store['calibrations'])
            selector.text = name
            name_field.text = name
            fill(cal)
            if cal.get('result') is None and apply_box.active:
                apply_box.active = False
            show_result()
            draw_plot()
            store_current()

        def rename(*args):
            name = name_field.text.strip()
            if not name or name == current[0]:
                name_field.text = current[0]
                return
            if name in store['calibrations']:
                name_field.text = current[0]
                return
            store['calibrations'] = {
                (name if key == current[0] else key): value
                for key, value in store['calibrations'].items()}
            current[0] = name
            selector.values = list(store['calibrations'])
            selector.text = name
            store_current()

        def meV(value):
            return f'{value:.1f}' if value < 10 else f'{value:.0f}'

        def show_result():
            result_grid.clear_widgets()
            result = cal.get('result')
            if cal.get('error'):
                result_grid.add_widget(label(
                    f"[color=ffa640]{cal['error']}[/color]", halign='left'))
                return
            if not result:
                result_grid.add_widget(label(
                    '[color=999999]Add at least 3 points and the '
                    'reference peak[/color]', halign='left'))
                return
            for name, key, unit, digits in [
                    ('Energy offset', 'energy_offset', 'eV', '.4f'),
                    ('TOF distance', 'tof_distance', 'm', '.5f'),
                    ('Time offset', 'time_offset', 's', '.4e')]:
                value, err = result[key]['value'], result[key]['stderr']
                err = '' if err is None else f'± {err:.2g}'
                result_grid.add_widget(label(name, grey, 'left'))
                result_grid.add_widget(label(f'{value:{digits}} {unit}',
                                             halign='right'))
                result_grid.add_widget(label(f'[color=999999]{err}[/color]',
                                             halign='left'))
            def colored(value):
                color = '7CFC00' if value < 50 else ('ffa640' if value < 200
                                                     else 'ff5c5c')
                return f'[color={color}]{meV(value)}[/color]'

            dev = result['max_dev']*1000
            result_grid.add_widget(label('Deviation', grey, 'left'))
            result_grid.add_widget(label(f'max {colored(dev)} meV',
                                         halign='right'))
            if 'mean_dev' in result:
                mean = result['mean_dev']*1000
                result_grid.add_widget(label(
                    f"mean {colored(mean)} [color=999999]± "
                    f"{meV(result['std_dev']*1000)}[/color] meV",
                    halign='left'))
            else:
                result_grid.add_widget(label(''))

        def draw_plot():
            from matplotlib.figure import Figure
            from io import BytesIO
            fig = Figure(figsize=(6.4, 4.3), dpi=150)
            ax = fig.add_subplot()
            found = [i for i in points() if i[3] is not None]
            result = cal.get('result')
            if result and found:
                try:
                    t_ok = np.array([i[1] for i in found])
                    span = max(np.ptp(t_ok)*0.2, 1)
                    t = np.linspace(t_ok.min() - span, t_ok.max() + span,
                                    300)
                    curve = tof_energy(
                        t, result['tof_distance']['value'],
                        result['time_offset']['value'],
                        result['energy_offset']['value'],
                        float(advanced['binwidth'].text),
                        int(float(advanced['binning'].text)),
                        float(advanced['sign'].text))
                    ax.plot(t, curve, '--', color='#1f77b4', lw=1.4,
                            label='Fit')
                except (ValueError, KeyError, TypeError):
                    pass
            ref = number(ref_bias.text)
            labelled = set()
            for bias, tof, peak, be in found:
                is_ref = ref is not None and bias == ref
                name = 'Peak 1' if peak == 1 else 'Peak 2'
                ax.plot(tof, be, 'o' if peak == 1 else 's',
                        ms=8 if is_ref else 7,
                        color='#e6a800' if is_ref else
                        ('#d62728' if peak == 1 else '#2ca02c'),
                        label=None if name in labelled else name)
                labelled.add(name)
                ax.annotate(f'{bias:g} V', (tof, be),
                            textcoords='offset points', xytext=(8, -14),
                            fontsize=10)
            ax.set_xlabel('TOF (bins)', fontsize=14)
            kinetic = (number(advanced['sign'].text) or -1) > 0
            ax.set_ylabel(('Kinetic' if kinetic else 'Binding') +
                          ' energy (eV)', fontsize=14)
            ax.grid(ls='-.', color='0.85')
            ax.tick_params(labelsize=11, direction='in', top=True,
                           right=True)
            ax.ticklabel_format(useOffset=False, style='plain')
            if found:
                ax.legend(fontsize=11, frameon=False, loc='upper left')
            fig.tight_layout()
            data = BytesIO()
            fig.savefig(data, format='png')
            data.seek(0)
            plot_image.texture = CoreImage(data, ext='png').texture

        def refresh_table():
            ref = number(ref_bias.text)
            for i, row in enumerate(rows):
                bias = number(row['bias'].text)
                be = expected(bias)
                is_ref = ref is not None and bias == ref
                text = '' if be is None else f'{be:.2f}'
                shift = number(peak2_offset.text)
                if (be is not None and shift is not None and
                        peak2_btn.state == 'down'):
                    text += f' / {be + shift:.2f}'
                if is_ref:
                    text = f'[b]{text}  [color=ffd24d]REF[/color][/b]'
                row['be'].text = text
                row['be'].color = (config.kivy_color_white if is_ref
                                   else config.kivy_color_title)
                row['be'].shade_color.rgba = (
                    (0.12, 0.3, 0.38, 1) if is_ref else
                    ((0.16, 0.16, 0.16, 1) if i % 2 == 0
                     else (0.13, 0.13, 0.13, 1)))
                for key in ['bias', 'tof', 'tof2']:
                    row[key].background_color = ((0.72, 0.9, 1, 1) if is_ref
                                                 else (1, 1, 1, 1))
            adv_toggle.text = adv_text()

        def run_fit():
            for event in pending:
                event.cancel()
            pending.clear()
            found = points()
            tof_v = [i[1] for i in found]
            be_v = [i[3] for i in found]
            cal['result'], cal['error'] = None, None
            if len(tof_v) >= 3 and None not in be_v:
                try:
                    cal['result'] = fit_tof_calibration(
                        tof_v, be_v,
                        binwidth=float(advanced['binwidth'].text),
                        binning=int(float(advanced['binning'].text)),
                        sign=float(advanced['sign'].text),
                        energy_offset=float(
                            advanced['init_energy_offset'].text),
                        tof_distance=float(
                            advanced['init_tof_distance'].text),
                        time_offset=float(
                            advanced['init_time_offset'].text))
                except Exception as err:
                    cal['error'] = f'Fit failed: {err}'
            if not cal['result'] and apply_box.active:
                apply_box.active = False
            show_result()
            draw_plot()
            store_current()

        def changed():
            if building:
                return
            refresh_table()
            if not pending:
                pending.append(Clock.schedule_once(lambda dt: run_fit(),
                                                   0.4))

        def choose_file(save):
            global _qt_app
            try:
                from matplotlib.backends.qt_compat import QtWidgets
                _qt_app = (QtWidgets.QApplication.instance()
                           or QtWidgets.QApplication([]))
                start = self.directory_input.text.strip()
                if not os.path.isdir(start):
                    start = os.path.expanduser('~')
                if save:
                    safe = re.sub(r'[^\w.-]+', '_', current[0]).strip('_')
                    name = QtWidgets.QFileDialog.getSaveFileName(
                        None, 'Save energy calibration',
                        os.path.join(start, f'{safe or "calibration"}.json'),
                        'JSON (*.json)')[0]
                else:
                    name = QtWidgets.QFileDialog.getOpenFileName(
                        None, 'Load energy calibration', start,
                        'JSON (*.json)')[0]
                return name or None
            except Exception as err:
                report_error('Unable to open the file dialog!', err)
                return None

        def pick_run(callback):
            folder = self.directory_input.text.strip()
            try:
                runs = list_runs(folder)[0]
            except OSError:
                runs = []
            content = BoxLayout(orientation='vertical', spacing=8, padding=8)
            picker = Popup(title='Add from run: select one run',
                           content=content, size_hint=(0.7, 0.75),
                           title_font=font,
                           title_size=config.kivy_font_size_title)
            if not runs:
                content.add_widget(label(f'No runs found in:\n{folder}',
                                         config.kivy_color_title))
                content.add_widget(button('Close', picker.dismiss,
                                          size_hint_y=None, height=rh*1.25))
                picker.open()
                return
            filter_input = TextInput(multiline=False, font_name=font,
                                     font_size=fs, size_hint_y=None,
                                     height=rh, hint_text='Filter')
            content.add_widget(filter_input)
            grid = GridLayout(cols=6, spacing=6, size_hint_y=None)
            grid.bind(minimum_height=grid.setter('height'))
            run_scroll = ScrollView(bar_width=10,
                                    scroll_type=['bars', 'content'])
            run_scroll.add_widget(grid)
            content.add_widget(run_scroll)

            def choose(run):
                picker.dismiss()
                callback(run)

            def show(*args):
                text = filter_input.text.strip().lower()
                grid.clear_widgets()
                for run in runs:
                    if text in run.lower():
                        grid.add_widget(button(
                            run, lambda run=run: choose(run),
                            (1, 1, 1, 1), size_hint_y=None, height=rh*1.4))

            filter_input.bind(text=show)
            content.add_widget(button('Cancel', picker.dismiss,
                                      size_hint_y=None, height=rh*1.25))
            show()
            picker.open()

        def from_run():
            pick_run(load_run)

        def load_run(run):
            run = run[:-1] if run.endswith('s') else run
            folder = self.directory_input.text.strip()
            from_run_btn.text = 'Loading...'
            from_run_btn.disabled = True

            def worker():
                try:
                    x, y = read_tof_profile(folder, run)
                except Exception as err:
                    Clock.schedule_once(lambda dt, err=err: loaded(
                        run, None, None, None, err))
                    return
                try:
                    bias = f'{read_bias(folder, run):.6g}'
                except Exception:
                    bias = ''
                Clock.schedule_once(lambda dt: loaded(run, x, y, bias, None))

            threading.Thread(target=worker, daemon=True).start()

        def loaded(run, x, y, bias, err):
            from_run_btn.text = 'Add from run'
            from_run_btn.disabled = False
            if err is not None:
                report_error(f'Unable to load run {run}!', err)
                return
            open_run_window(f'{run}s', x, y, bias)

        def send_tof(target, peak, bias, tof):
            text = f'{tof:.6g}'
            if target.get('row') not in rows:
                empty = [row for row in rows if not any(
                    row[key].text.strip() for key in ['bias', 'tof', 'tof2'])]
                if empty:
                    target['row'] = empty[0]
                    empty[0]['bias'].text = bias
                else:
                    add_row(bias)
                    target['row'] = rows[-1]
                target['row']['tof' if peak == 1 else 'tof2'].text = text
            else:
                target['row']['tof' if peak == 1 else 'tof2'].text = text
            if peak == 2 and peak2_btn.state != 'down':
                peak2_btn.state = 'down'
            refresh_table()
            run_fit()

        def open_run_window(run, x, y, bias):
            from matplotlib.widgets import Button as MplButton
            from matplotlib.ticker import AutoMinorLocator, MaxNLocator
            cfg = read_config()
            shell = get_ipython()
            if shell is not None:
                shell.run_line_magic('matplotlib', 'qt')
            plt.rcParams.update({
                'font.size': cfg.get('font_size', 20),
                'font.family': cfg.get('font_family', 'serif'),
                'axes.linewidth': cfg.get('axes_linewidth', 1.1)})
            line_width = cfg.get('line_width_d', 0.75)
            marker_size = cfg.get('marker_size_d', 3.5)
            opacity = cfg.get('line_op_d', 70)/100
            tick = cfg.get('t_tick_length', 6)
            fig = plt.figure(figsize=(cfg.get('fig_width', 7)*1.5,
                                      cfg.get('fig_height', 5)*1.5*1.25),
                             dpi=cfg.get('dpi', 600)/cfg.get('dpi_scale', 7.5))
            try:
                fig.canvas.manager.set_window_title(f'Add from run {run}')
            except AttributeError:
                pass
            ax = fig.add_axes([0.15, 0.3, 0.8, 0.65])
            scale = y.max() if y.max() > 0 else 1
            bias_text = f'bias = {bias} V' if bias else 'bias not found'
            ax.plot(x, y/scale, cfg.get('line_type_d', 'o-'), color='blue',
                    markersize=marker_size, linewidth=line_width,
                    alpha=opacity, label=f'Run {run}, {bias_text}')
            kinetic = (number(advanced['sign'].text) or -1) > 0
            short = 'KE' if kinetic else 'BE'
            ax.set_xlabel(('Kinetic' if kinetic else 'Binding') +
                          ' energy (karb. units)', labelpad=10,
                          fontsize=cfg.get('font_size_axis', 28))
            ax.set_ylabel('Intensity (arb. units)', labelpad=10,
                          fontsize=cfg.get('font_size_axis', 28))
            ax.grid(which='major', axis='both', color='lightgrey',
                    linestyle=cfg.get('line_type_grid_d', '-.'),
                    alpha=cfg.get('line_op_grid_d', 100)/100,
                    linewidth=cfg.get('line_width_grid_d', 1.5))
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.xaxis.set_minor_locator(AutoMinorLocator(
                cfg.get('t_n_ticks_minor', 5)))
            ax.yaxis.set_minor_locator(AutoMinorLocator(
                cfg.get('t_n_ticks_minor', 5)))
            ax.tick_params(axis='both', which='major', length=tick,
                           width=tick/4)
            ax.tick_params(axis='both', which='minor', length=tick/1.5,
                           width=tick/4)
            ax.ticklabel_format(axis='x', useOffset=False, style='plain')
            ax.set_xlim(*((x.min(), x.max()) if kinetic
                          else (x.max(), x.min())))
            legend_size = cfg.get('font_size', 20) - 2

            def legend():
                ax.legend(loc='best', fontsize=legend_size, markerscale=2)

            legend()
            status = fig.text(0.15, 0.165, 'Zoom to one peak, then press '
                              'Fit', fontsize=legend_size - 2,
                              color='#00563f')
            target = {'row': None}
            drawn = []

            def fit(peak):
                low, high = sorted(ax.get_xlim())
                mask = (x >= low) & (x <= high)
                try:
                    center, fwhm, curve = fit_voigt_peak(x[mask], y[mask])
                except Exception as err:
                    status.set_text(f'Fit failed: {err}')
                    status.set_color('#cc5500')
                    fig.canvas.draw_idle()
                    return
                for item in drawn:
                    item.remove()
                drawn.clear()
                fine = np.linspace(x[mask].min(), x[mask].max(),
                                   mask.sum()*10)
                fine_curve = np.interp(fine, x[mask], curve)
                drawn.append(ax.plot(
                    fine, fine_curve/scale, '-', color='tab:red',
                    linewidth=line_width*4, alpha=opacity,
                    label=f'Fit: {short} = {center:.4f} karb. units, '
                          f'FWHM = {fwhm:.4f} karb. units')[0])
                legend()
                ax.set_xlim(*((low, high) if kinetic else (high, low)))
                row = f'row {bias} V' if bias else 'new row, type the bias'
                status.set_text(f'Peak {peak}: {center*1000:.1f} bins  →  '
                                f'TOF {peak}, {row}')
                status.set_color('#00563f')
                fig.canvas.draw_idle()
                Clock.schedule_once(lambda dt: send_tof(
                    target, peak, bias, center*1000))

            widgets = []
            for left, text, color, callback in [
                    (0.15, 'Fit → TOF 1', '#00563f', lambda e: fit(1)),
                    (0.425, 'Fit → TOF 2', '#00563f', lambda e: fit(2)),
                    (0.70, 'Close', '#555555', lambda e: plt.close(fig))]:
                widget = MplButton(fig.add_axes([left, 0.03, 0.25, 0.08]),
                                   text, color=color, hovercolor=color)
                widget.label.set_color('white')
                widget.label.set_fontweight('bold')
                widget.label.set_fontsize(legend_size)
                widget.on_clicked(callback)
                widgets.append(widget)
            fig._pesdata_widgets = widgets
            if shell is not None and cfg.get('matplotlib') != 'qt':
                fig.canvas.mpl_connect('close_event', lambda event: shell.
                                       run_line_magic('matplotlib', 'inline'))
            fig.show()
            if shell is None:
                plt.show(block=False)

        def import_dat():
            global _qt_app
            try:
                from matplotlib.backends.qt_compat import QtWidgets
                _qt_app = (QtWidgets.QApplication.instance()
                           or QtWidgets.QApplication([]))
                start = self.directory_input.text.strip()
                if not os.path.isdir(start):
                    start = os.path.expanduser('~')
                name = QtWidgets.QFileDialog.getOpenFileName(
                    None, 'Import TOF positions', start,
                    'Data (*.dat *.txt *.csv);;All files (*)')[0]
            except Exception as err:
                report_error('Unable to open the file dialog!', err)
                return
            if name:
                import_positions(name)

        def import_positions(name):
            nonlocal building
            try:
                runs, tofs = read_tof_positions(name)
            except Exception as err:
                report_error('Unable to read the TOF positions!', err)
                return
            folder = self.directory_input.text.strip()
            biases, missing = [], []
            for run in runs:
                try:
                    biases.append(f'{read_bias(folder, run):.6g}')
                except Exception as err:
                    biases.append('')
                    missing.append(str(err.args[0] if err.args else err))
            building = True
            for row in list(rows):
                remove_row(row)
            for bias, tof in zip(biases, tofs):
                add_row(bias, f'{tof:.6g}')
            building = False
            refresh_table()
            run_fit()
            if missing:
                cal['error'] = ('Bias not found, type it in: ' +
                                '; '.join(missing[:3]) +
                                (' ...' if len(missing) > 3 else ''))
                show_result()
                cal['error'] = None

        def save_file():
            name = choose_file(True)
            if name:
                data = state()
                data['name'] = current[0]
                with open(name, 'w') as json_file:
                    json.dump(data, json_file, indent=1)

        def load_file():
            name = choose_file(False)
            if not name:
                return
            try:
                with open(name, 'r') as json_file:
                    data = json.load(json_file)
                if not isinstance(data, dict):
                    raise ValueError('Not a calibration file')
                store_current()
                base = str(data.pop('name', '') or os.path.splitext(
                    os.path.basename(name))[0])
                new = base
                if new in store['calibrations']:
                    new = new_calibration_name(store, base)
                entry = dict(CALIB_DEFAULTS)
                entry.update({key: value for key, value in data.items()
                              if key in CALIB_DEFAULTS})
                store['calibrations'][new] = entry
                switch(new)
                run_fit()
            except Exception as err:
                report_error('Unable to load the calibration!', err)

        def fill(data):
            nonlocal building
            building = True
            for row in list(rows):
                remove_row(row)
            peak2_btn.state = 'down' if data.get('peak2') else 'normal'
            peak2_offset.text = str(data.get('peak2_offset', '3.7'))
            for point in data.get('points') or [['', '']]:
                add_row(*(list(point) + ['', ''])[:3])
            relayout()
            ref_be.text = str(data.get('ref_be', ''))
            ref_bias.text = str(data.get('ref_bias', ''))
            for key in advanced:
                advanced[key].text = str(data.get(key, CALIB_DEFAULTS[key]))
            building = False
            refresh_table()

        def toggle_apply(box, value):
            if value and not cal.get('result'):
                box.active = False
                cal['error'] = 'Make a successful fit first'
                show_result()
                cal['error'] = None
                return
            store_current()

        popup = Popup(title='Energy calibration', content=root,
                      size_hint=(0.9, 0.92), title_font=font,
                      title_size=config.kivy_font_size_title)
        buttons = BoxLayout(size_hint_y=None, height=rh*1.25, spacing=10)
        for text, callback in [('Close', popup.dismiss), ('Load', load_file),
                               ('Save', save_file), ('Fit', run_fit)]:
            buttons.add_widget(button(text, callback,
                                      font_size=config.kivy_font_size_title
                                      * 0.9))
        apply_row = shade(BoxLayout(padding=(14, 0), spacing=6),
                          (0.12, 0.3, 0.38, 1))
        apply_box = CheckBox(active=store['enabled'] and
                             bool(cal.get('result')), size_hint_x=0.22)
        apply_row.add_widget(apply_box)
        apply_row.add_widget(label('[b]Apply calibration[/b]', halign='left',
                                   font_size=config.kivy_font_size_title
                                   * 0.9))
        buttons.add_widget(apply_row)
        root.add_widget(buttons)

        def closed(*args):
            for event in pending:
                event.cancel()
            rename()
            store_current()

        popup.bind(on_dismiss=closed)
        def confirm_delete():
            box = BoxLayout(orientation='vertical', spacing=10, padding=8)
            ask = Popup(title='Delete calibration', content=box,
                        size_hint=(0.45, 0.3), title_font=font,
                        title_size=config.kivy_font_size_title)
            box.add_widget(label(f'Delete "{current[0]}"?\n'
                                 '[color=999999]This cannot be undone.'
                                 '[/color]'))
            row = BoxLayout(size_hint_y=None, height=rh*1.25, spacing=10)
            row.add_widget(button('Cancel', ask.dismiss))

            def yes():
                ask.dismiss()
                delete_calibration()

            row.add_widget(button('Delete', yes, (0.75, 0.25, 0.25, 1)))
            box.add_widget(row)
            ask.open()

        for text, callback in [('New', new_calibration),
                               ('Delete', confirm_delete)]:
            select_row.add_widget(button(text, callback, size_hint_x=0.14))
        selector.bind(text=lambda w, v: switch(v) if v != current[0]
                      else None)
        name_field.bind(on_text_validate=rename,
                        focus=lambda w, v: None if v else rename())
        fill(cal)
        show_result()
        draw_plot()
        apply_box.bind(active=toggle_apply)
        self.calib_popup = popup
        popup.open()

    def memory_figures(self):
        alive = []
        for fig in list(SLICE_MEMORY['figures']):
            if plt.fignum_exists(fig.number):
                alive.append(fig)
            else:
                SLICE_MEMORY['figures'].remove(fig)
        return alive

    def memory_snapshot(self, cut, family):
        base = copy.copy(cut)
        base.cuts = [np.array(i, dtype=float).copy() for i in cut.cuts]
        base.memory_family = family
        base.memory_signature = cut_signature(cut, family)
        cut.memory_base = base
        return base

    def memory_key(self, signature, source=None):
        if not SLICE_MEMORY['enabled']:
            return ()
        return tuple((id(entry), entry['name'])
                     for entry in SLICE_MEMORY['entries']
                     if entry['show'] and entry['signature'] == signature
                     and (source is None or entry['source'] != source))

    def join_memory(self, cut, source=None):
        if not SLICE_MEMORY['enabled']:
            return
        signature = cut.memory_base.memory_signature
        self.memory_last = signature
        for n, entry in enumerate(SLICE_MEMORY['entries']):
            if not entry['show'] or entry['signature'] != signature or \
                    (source is not None and entry['source'] == source):
                continue
            color = MEMORY_COLORS[n % len(MEMORY_COLORS)]
            many = len(entry['curves']) > 1
            for x, y, label in entry['curves']:
                name = entry['name'] + (f': {label}' if many else '')
                cut.add_memory(x, y, f'{name} (memory)', color)

    def memory_legend(self, ax, cut, legend):
        if legend and getattr(cut, 'n_real', len(cut.cuts)) < len(cut.cuts) \
                and ax.get_legend() is None:
            ax.legend(loc='best', fontsize=config.font_size - 2,
                      markerscale=2)

    def attach_memory(self, fig, plot, options, fit=None):
        base = getattr(self.cut, 'memory_base', None)
        if base is None:
            return
        ax = plot.axs[-1] if isinstance(plot.axs, np.ndarray) else plot.axs
        self.memory_legend(ax, self.cut, self.k6.state == 'down')
        self.memory_last = base.memory_signature
        if not hasattr(fig, 'memory_id'):
            fig.memory_id = SLICE_MEMORY['next_id']
            SLICE_MEMORY['next_id'] += 1
        fig.memory_info = {'base': base, 'plot': plot, 'options': options,
                           'fit': fit, 'legend': self.k6.state == 'down',
                           'ax': ax}
        fig.memory_drawn = self.memory_key(base.memory_signature,
                                           fig.memory_id)
        fig.memory_hide_current = False

        def after_redraw(cut):
            fig.memory_info['base'] = getattr(cut, 'memory_base',
                                              fig.memory_info['base'])
            fig.memory_drawn = self.memory_key(
                fig.memory_info['base'].memory_signature, fig.memory_id)
            self.apply_current_visibility(fig)

        fig.after_redraw = after_redraw
        SLICE_MEMORY['figures'].append(fig)
        toolbar = getattr(fig.canvas.manager, 'toolbar', None)
        if toolbar is not None and hasattr(toolbar, 'insertAction'):
            try:
                from matplotlib.backends.qt_compat import QtGui, QtWidgets
                action = getattr(QtGui, 'QAction', None) or QtWidgets.QAction
                keep = action('Keep slices', toolbar)
                memory = action('', toolbar)
                memory.setCheckable(True)
                current = action('', toolbar)
                current.setCheckable(True)
                listing = action('Memory list', toolbar)
                keep.setToolTip('Store the slices of this plot in the '
                                'memory for this session')
                memory.setToolTip('Show or hide stored slices in all '
                                  'slice plots')
                current.setToolTip('Show or hide the slices of this run '
                                   'in this window')
                listing.setToolTip('Choose, rename, delete or export '
                                   'stored slices')
                first = toolbar.actions()[0] if toolbar.actions() else None
                separator = toolbar.insertSeparator(first)
                for item in (keep, memory, current, listing):
                    toolbar.insertAction(separator, item)
                for item in (keep, memory, current, listing):
                    toolbar.widgetForAction(item).setStyleSheet(
                        'QToolButton {font-weight: bold; padding: 2px 8px; '
                        'color: white; background: #00563f; '
                        'border-radius: 3px; margin: 2px} '
                        'QToolButton:checked {background: #2f9fd0}')
                keep.triggered.connect(lambda *a: self.keep_slices(fig))
                memory.toggled.connect(lambda on: self.set_memory(on))
                current.toggled.connect(
                    lambda on: self.set_current_visible(fig, on))
                listing.triggered.connect(lambda *a: Clock.schedule_once(
                    lambda dt: self.show_memory_list()))
                fig.memory_actions = (keep, memory, listing, current)
            except Exception as err:
                print(f'Slice memory buttons are not available: {err}')
        self.update_memory_actions()

    def update_memory_actions(self):
        count = len(SLICE_MEMORY['entries'])
        for fig in self.memory_figures():
            actions = getattr(fig, 'memory_actions', None)
            if not actions:
                continue
            try:
                memory = actions[1]
                memory.blockSignals(True)
                word = 'Hide' if SLICE_MEMORY['enabled'] else 'Show'
                memory.setText(f'{word} memory ({count})')
                memory.setChecked(SLICE_MEMORY['enabled'])
                memory.blockSignals(False)
                current = actions[3]
                current.blockSignals(True)
                hidden = getattr(fig, 'memory_hide_current', False)
                current.setText('Show current slices' if hidden
                                else 'Hide current slices')
                current.setChecked(hidden)
                current.blockSignals(False)
            except (RuntimeError, IndexError):
                pass

    def set_current_visible(self, fig, hidden):
        fig.memory_hide_current = bool(hidden)
        self.apply_current_visibility(fig)
        self.update_memory_actions()
        fig.canvas.draw_idle()

    def apply_current_visibility(self, fig):
        info = getattr(fig, 'memory_info', None)
        if info is None:
            return
        ax = info['ax']
        hidden = getattr(fig, 'memory_hide_current', False)
        for item in list(ax.lines) + list(ax.collections):
            if '(memory)' not in str(item.get_label()) and \
                    item.get_gid() != 'memory':
                item.set_visible(not hidden)
        if ax.get_legend() is not None:
            handles = [i for i in list(ax.lines) + list(ax.collections)
                       if i.get_visible() and
                       not str(i.get_label()).startswith('_')]
            if handles:
                ax.legend(handles=handles, loc='best',
                          fontsize=config.font_size - 2, markerscale=2)
            else:
                ax.get_legend().remove()

    def keep_slices(self, fig):
        info = getattr(fig, 'memory_info', None)
        if info is None:
            return
        base = info['base']
        coords = np.asarray(base.coords, dtype=float).copy()
        curves = []
        for i, values in enumerate(base.cuts):
            if base.cor:
                label = base.memory_family
            else:
                label = f'{base.var_n}$_{i+1}$ = {base.positions[i]:g}'
            curves.append((coords, np.array(values, dtype=float), label))
        if not curves:
            return
        for entry in SLICE_MEMORY['entries']:
            if entry['source'] == fig.memory_id and \
                    len(entry['curves']) == len(curves) and \
                    all(np.array_equal(a[1], b[1], equal_nan=True)
                        for a, b in zip(entry['curves'], curves)):
                return
        name = f'Run {base.run_num_o} · {base.memory_family}'
        if not base.cor:
            name += ' ' + ','.join(f'{i:g}' for i in base.positions)
        if len(name) > 40:
            name = name[:39] + '…'
        SLICE_MEMORY['entries'].append({
            'name': name, 'show': True, 'curves': curves,
            'signature': base.memory_signature, 'source': fig.memory_id})
        self.update_memory_actions()
        self.redraw_memory()

    def set_memory(self, on):
        SLICE_MEMORY['enabled'] = bool(on)
        self.update_memory_actions()
        self.redraw_memory()

    def redraw_memory(self):
        for fig in self.memory_figures():
            self.rebuild_figure(fig)

    def rebuild_figure(self, fig):
        info = getattr(fig, 'memory_info', None)
        if info is None:
            return
        key = self.memory_key(info['base'].memory_signature, fig.memory_id)
        if key == getattr(fig, 'memory_drawn', None):
            return
        fig.memory_drawn = key
        try:
            base = info['base']
            cut = copy.copy(base)
            cut.cuts = [np.array(i, dtype=float).copy() for i in base.cuts]
            cut.memory_base = base
            for name in ('n_real', 'memory_labels', 'memory_colors'):
                cut.__dict__.pop(name, None)
            self.join_memory(cut, fig.memory_id)
            for name in info['options']:
                getattr(cut, name)()
            if info['fit'] is not None:
                cut.make_fit(info['fit'])
            ax = info['ax']
            ax.cla()
            cut.axs_plot(ax)
            if info['legend']:
                info['plot'].legend_plot()
            self.memory_legend(ax, cut, info['legend'])
            self.apply_current_visibility(fig)
            fig.canvas.draw_idle()
        except Exception as err:
            print(f'Unable to redraw the slice memory: {err}')

    def show_memory_list(self):
        fs = config.kivy_font_size
        rh = fs*1.75*font_scale()
        font = config.kivy_font
        grey = (0.75, 0.75, 0.75, 1)
        entries = SLICE_MEMORY['entries']
        current = getattr(self, 'memory_last', None)

        def shade(widget, rgba):
            with widget.canvas.before:
                Color(*rgba)
                rect = Rectangle(pos=widget.pos, size=widget.size)
            widget.bind(pos=lambda w, v: setattr(rect, 'pos', v),
                        size=lambda w, v: setattr(rect, 'size', v))
            return widget

        def label(text, color=config.kivy_color_white, **kw):
            kw.setdefault('font_size', fs)
            widget = Label(text=text, color=color, markup=True,
                           font_name=font, halign='center', valign='middle',
                           **kw)
            widget.bind(size=lambda w, v: setattr(w, 'text_size', v))
            return widget

        def button(text, callback, color=config.kivy_color_button, **kw):
            widget = Button(text=text, bold=True, font_name=font,
                            font_size=kw.pop('font_size',
                                             config.kivy_font_size_title*0.9),
                            background_color=color, **kw)
            widget.bind(on_release=lambda *a: callback())
            return widget

        root = BoxLayout(orientation='vertical', spacing=10, padding=8)
        card = shade(BoxLayout(orientation='vertical', padding=8, spacing=6),
                     (0.2, 0.2, 0.2, 1))
        widths = [0.08, 0.32, 0.22, 0.3, 0.08]
        head = GridLayout(cols=5, size_hint_y=None, height=rh, spacing=4)
        for text, width in zip(['Show', 'Name', 'Slices', 'Axis · type', ''],
                               widths):
            head.add_widget(shade(label(f'[b]{text}[/b]', grey,
                                        size_hint_x=width),
                                  (0.26, 0.26, 0.26, 1)))
        card.add_widget(head)
        grid = GridLayout(cols=5, size_hint_y=None, spacing=4,
                          row_default_height=rh*1.1, row_force_default=True)
        grid.bind(minimum_height=grid.setter('height'))
        scroll = ScrollView(do_scroll_x=False)
        scroll.add_widget(grid)
        card.add_widget(scroll)
        root.add_widget(card)
        root.add_widget(label(
            '[color=999999]Checked curves join slice plots of the same kind '
            '(same axis, same keyword) and get the same processing (Norm, '
            'Smooth, d/dx, Align, Difference, Waterfall, Fit). Orange ones '
            'do not match the last slice plot.[/color]', size_hint_y=None, height=rh, font_size=fs*0.8))
        boxes = []

        def changed(*args):
            Clock.unschedule(redraw)
            Clock.schedule_once(redraw, 0.15)

        def redraw(dt):
            self.redraw_memory()

        def fill():
            grid.clear_widgets()
            boxes.clear()
            for entry in entries:
                box = CheckBox(active=entry['show'], size_hint_x=widths[0])

                def show(widget, value, entry=entry):
                    entry['show'] = value
                    changed()

                box.bind(active=show)
                boxes.append(box)
                name = TextInput(text=entry['name'], multiline=False,
                                 font_name=font, font_size=fs,
                                 size_hint_x=widths[1], write_tab=False)

                def rename(widget, *args, entry=entry):
                    if widget.text.strip() and \
                            widget.text.strip() != entry['name']:
                        entry['name'] = widget.text.strip()
                        changed()

                name.bind(on_text_validate=rename,
                          focus=lambda w, v, rename=rename: None if v
                          else rename(w))
                count = len(entry['curves'])
                axes = memory_text(entry)
                if current and entry['signature'] != current:
                    axes = f'[color=ffa640]{axes}[/color]'
                grid.add_widget(box)
                grid.add_widget(name)
                grid.add_widget(shade(label(
                    f"{count} curve{'s' if count > 1 else ''}",
                    config.kivy_color_title, size_hint_x=widths[2]),
                    (0.16, 0.16, 0.16, 1)))
                grid.add_widget(shade(label(axes, size_hint_x=widths[3],
                                            font_size=fs*0.8),
                                      (0.16, 0.16, 0.16, 1)))
                grid.add_widget(button('-', lambda entry=entry: remove(entry),
                                       (0.75, 0.25, 0.25, 1),
                                       size_hint_x=widths[4],
                                       font_size=config.kivy_font_size_title))
            if not entries:
                grid.add_widget(label('[color=999999]Nothing stored yet. '
                                      'Press Keep in a slice plot.[/color]'))
                for i in range(4):
                    grid.add_widget(Widget())

        def remove(entry):
            entries.remove(entry)
            fill()
            self.update_memory_actions()
            changed()

        def show_all(value):
            for entry in entries:
                entry['show'] = value
            fill()
            changed()

        def clear():
            entries.clear()
            fill()
            self.update_memory_actions()
            changed()

        def export():
            global _qt_app
            if not entries:
                return
            try:
                from matplotlib.backends.qt_compat import QtWidgets
                _qt_app = (QtWidgets.QApplication.instance()
                           or QtWidgets.QApplication([]))
                start = self.directory_input.text.strip()
                if not os.path.isdir(start):
                    start = os.path.expanduser('~')
                name = QtWidgets.QFileDialog.getSaveFileName(
                    None, 'Export slice memory',
                    os.path.join(start, 'slice_memory.dat'),
                    'Data (*.dat *.txt)')[0]
                if not name:
                    return
                with open(name, 'w') as file:
                    for entry in entries:
                        for x, y, text in entry['curves']:
                            plain = re.sub(r'[$_{}]', '', f"{entry['name']} | "
                                           f"{text} | {memory_text(entry)}")
                            file.write(f'# {plain}\n')
                            for i, j in zip(x, y):
                                file.write(f'{i:.10g}\t{j:.10g}\n')
                            file.write('\n')
            except Exception as err:
                report_error('Unable to export the slice memory!', err)

        popup = Popup(title='Slice memory (this session)', content=root,
                      size_hint=(0.75, 0.6), title_font=font,
                      title_size=config.kivy_font_size_title)
        buttons = BoxLayout(size_hint_y=None, height=rh*1.25, spacing=10)
        for text, callback, color in [
                ('Close', popup.dismiss, config.kivy_color_button),
                ('Show all', lambda: show_all(True),
                 config.kivy_color_button),
                ('Hide all', lambda: show_all(False),
                 config.kivy_color_button),
                ('Export .dat', export, config.kivy_color_button),
                ('Clear all', clear, (0.75, 0.25, 0.25, 1))]:
            buttons.add_widget(button(text, callback, color))
        root.add_widget(buttons)
        fill()
        popup.open()

    def choose_folder(self):
        global _qt_app
        try:
            from matplotlib.backends.qt_compat import QtWidgets
            _qt_app = (QtWidgets.QApplication.instance()
                       or QtWidgets.QApplication([]))
            start = self.directory_input.text.strip()
            if not os.path.isdir(start):
                start = os.path.expanduser('~')
            folder = QtWidgets.QFileDialog.getExistingDirectory(
                None, 'Select data folder', start)
            if folder:
                self.directory_input.text = os.path.normpath(folder)
        except Exception as err:
            print(f'Unable to open the folder dialog: {err}')

    def choose_runs(self):
        folder = self.directory_input.text.strip()
        try:
            runs, sizes = list_runs(folder)
        except OSError:
            runs, sizes = [], {}
        typed = [r.strip() for r in self.run_numbers_input.text.split(',')
                 if r.strip()]

        def base(run):
            if run not in runs and run.lower().endswith('s') and \
                    run[:-1] in runs:
                return run[:-1]
            return run

        typed_base = [base(r) for r in typed]
        content = BoxLayout(orientation='vertical', spacing=8, padding=8)
        popup = Popup(title='Select runs', content=content,
                      size_hint=(0.85, 0.85))

        def make_button(text, callback, width=0.25):
            button = Button(text=text, bold=True,
                            background_color=config.kivy_color_button,
                            font_name=config.kivy_font,
                            font_size=config.kivy_font_size_title,
                            color=config.kivy_color_white,
                            size_hint=(width, 1))
            button.bind(on_press=callback)
            return button

        if not runs:
            content.add_widget(Label(
                text=f'No runs found in:\n{folder}',
                halign='center',
                font_name=config.kivy_font,
                font_size=config.kivy_font_size_title,
                color=config.kivy_color_title))
            row = BoxLayout(size_hint=(1, 0.15))
            row.add_widget(make_button('Close', popup.dismiss, 1))
            content.add_widget(row)
            popup.open()
            return

        row_height = config.kivy_font_size * font_scale() * 1.8
        toggles = {}
        for run in runs:
            toggles[run] = ToggleButton(
                text=f'{run}\n[color=c8c8c8]{format_size(sizes[run])}[/color]',
                markup=True,
                halign='center',
                state='down' if run in typed_base else 'normal',
                font_name=config.kivy_font,
                font_size=config.kivy_font_size,
                size_hint=(1, None),
                height=row_height * 1.8)

        top = BoxLayout(size_hint=(1, None), height=row_height, spacing=8)
        top.add_widget(Label(text='Filter',
                             font_name=config.kivy_font,
                             font_size=config.kivy_font_size_title,
                             color=config.kivy_color_title,
                             bold=True,
                             size_hint=(0.15, 1)))
        filter_input = TextInput(multiline=False,
                                 font_name=config.kivy_font,
                                 font_size=config.kivy_font_size,
                                 size_hint=(0.45, 1))
        top.add_widget(filter_input)
        counter = Label(font_name=config.kivy_font,
                        font_size=config.kivy_font_size,
                        color=config.kivy_color_title,
                        size_hint=(0.4, 1))
        top.add_widget(counter)
        content.add_widget(top)

        grid = GridLayout(cols=6, spacing=6, size_hint=(1, None))
        grid.bind(minimum_height=grid.setter('height'))
        scroll = ScrollView(bar_width=10, scroll_type=['bars', 'content'])
        scroll.add_widget(grid)
        content.add_widget(scroll)

        def visible():
            text = filter_input.text.strip().lower()
            return [r for r in runs if text in r.lower()]

        def update_counter(*args):
            chosen = [r for r in runs if toggles[r].state == 'down']
            total = format_size(sum(sizes[r] for r in chosen))
            counter.text = f'{len(chosen)} of {len(runs)} runs selected ({total})'

        def show(*args):
            grid.clear_widgets()
            for run in visible():
                grid.add_widget(toggles[run])
            update_font_sizes()

        def select_all(*args):
            for run in visible():
                toggles[run].state = 'down'

        def clear(*args):
            for toggle in toggles.values():
                toggle.state = 'normal'

        def apply(*args):
            suffix = 's' if static.state == 'down' else ''
            chosen = [r + suffix for r in runs if toggles[r].state == 'down']
            chosen += [r for r in typed if base(r) not in toggles]
            self.run_numbers_input.text = ','.join(chosen)
            popup.dismiss()

        for toggle in toggles.values():
            toggle.bind(state=update_counter)
        filter_input.bind(text=show)

        buttons = BoxLayout(size_hint=(1, None), height=row_height * 1.4,
                            spacing=8)
        known = [r for r in typed if base(r) in toggles]
        static = ToggleButton(
            text='Static (s)',
            state='down' if known and all(base(r) != r for r in known)
            else 'normal',
            font_name=config.kivy_font,
            font_size=config.kivy_font_size_title,
            size_hint=(0.2, 1))
        add_state_circle(static)
        buttons.add_widget(make_button('Select all', select_all, 0.2))
        buttons.add_widget(make_button('Clear', clear, 0.2))
        buttons.add_widget(static)
        buttons.add_widget(make_button('Apply', apply, 0.2))
        buttons.add_widget(make_button('Cancel', popup.dismiss, 0.2))
        content.add_widget(buttons)

        show()
        update_counter()
        popup.open()

    def suggestion(self, instance):
        try:
            items = self.run_numbers_input.text.split(',')
            item = items[-1]
            listdir = sorted(os.listdir(self.directory_input.text))
            listdir = [i.split('.')[0] for i in listdir]
            for i in ['fig_output', 'netCDF_maps', 'ASCII_output', 'Igor_output', 'TIFF_output']:
                try:
                    listdir.remove(i)
                except:
                    pass
            output = []
            for i in listdir:
                if item.lower() in i.lower():
                    output.append(i)
            try:
                items[-1] = output[-1]
            except:
                items[-1] = item
            self.run_numbers_input.text = ','.join(items)
        except Exception as err:
            print('Unable to autocomplete!')

    def suggestion_dir(self, instance):
        try:
            items = self.directory_input.text.split(os.sep)
            item = items[-1]
            if len(items[:-1]) > 1:
                listdir = sorted(os.listdir(os.sep.join(items[:-1])))
            else:
                listdir = sorted(os.listdir(items[0] + os.sep))
            listdir = [i.split('.')[0] for i in listdir]
            for i in ['fig_output', 'netCDF_maps', 'ASCII_output', 'Igor_output', 'TIFF_output']:
                try:
                    listdir.remove(i)
                except:
                    pass
            output = []
            for i in listdir:
                if item.lower() in i.lower():
                    output.append(i)
            try:
                items[-1] = output[0]
            except:
                items[-1] = item
            self.directory_input.text = os.sep.join(items)
        except Exception as err:
            print('Unable to autocomplete!')

    def callback_1_0(self, instance):
        if not self.busy:
            self.upload_runs.text = 'Loading...'

    def callback_1(self, instance):
        if self.busy:
            if self.busy_button is self.upload_runs:
                self.cancel_job()
            return
        try:
            with open('packages/config.json', 'r') as json_file:
                self.config = json.load(json_file)
            file_dir = self.directory_input.text
            file_type = scan_dir(file_dir)
            if file_type != self.config['file_type']:
                if file_type != 'UNKNOWN':
                    self.config['file_type'] = file_type
                    with open('packages/config.json', 'w') as json_file:
                        json.dump(self.config, json_file)
                    self.i2.unbind(on_press=self.callback_i2)
                    self.i2.unbind(on_press=self.callback_i2_a)
                    self.i5.unbind(on_press=self.callback_i5)
                    self.i5.unbind(on_press=self.callback_i5_a)
                    self.k2.unbind(on_press=self.callback_k2)
                    self.k2.unbind(on_press=self.callback_k2_a)
                    if file_type == 'CasaXPS':
                        from packages.PESdata_OOP import create_batch_CasaXPS as create_batch
                        self.i1.text = "Dim X/Dim Y ROI"
                        self.i2.text = 'Dim X: OFF'
                        self.i4.text = 'a.u.'
                        self.i5.text = 'Dim Y: OFF'
                        self.i7.text = 'a.u.'

                        self.k2.text = 'Dim Y'
                        self.l4.text = 'a.u.'
                        self.l7.text = 'a.u.'

                        self.window.clear_widgets()

                        self.box1.clear_widgets()
                        self.box1.add_widget(self.directory_label)
                        self.directory_input.size_hint = (1, 0.8)
                        self.box1.add_widget(self.directory_input)

                        self.box2.clear_widgets()
                        self.box2.add_widget(self.run_numbers_label)
                        self.run_numbers_input.size_hint = (1, 0.8)
                        self.box2.add_widget(self.run_numbers_input)

                        self.box7.clear_widgets()
                        self.box7.add_widget(self.create_map)

                        self.box9.clear_widgets()
                        self.box9.add_widget(self.i1)
                        self.box9.add_widget(self.i2)
                        self.box9.add_widget(self.i3)
                        self.box9.add_widget(self.i4)
                        self.box9.add_widget(self.i5)
                        self.box9.add_widget(self.i6)
                        self.box9.add_widget(self.i7)

                        self.i2.bind(on_press=self.callback_i2_a)
                        self.i5.bind(on_press=self.callback_i5_a)
                        self.k2.bind(on_press=self.callback_k2_a)

                        for i in [self.top, self.box1, self.box2, self.box3,
                                  self.box4, self.box7, self.box8, self.box9,
                                  self.box10, self.box11, self.box12,
                                  self.box13, self.box14, self.box15,
                                  self.box16]:
                            self.window.add_widget(i)
                    elif file_type == 'ibw':
                        from packages.PESdata_OOP import create_batch_ibw as create_batch
                        self.i1.text = "Dim X/Dim Y ROI"
                        self.i2.text = 'Dim X: OFF'
                        self.i4.text = 'a.u.'
                        self.i5.text = 'Dim Y: OFF'
                        self.i7.text = 'a.u.'

                        self.k2.text = 'Dim Y'
                        self.l4.text = 'a.u.'
                        self.l7.text = 'a.u.'

                        self.window.clear_widgets()

                        self.box1.clear_widgets()
                        self.box1.add_widget(self.directory_label)
                        self.directory_input.size_hint = (1, 0.8)
                        self.box1.add_widget(self.directory_input)

                        self.box2.clear_widgets()
                        self.box2.add_widget(self.run_numbers_label)
                        self.run_numbers_input.size_hint = (1, 0.8)
                        self.box2.add_widget(self.run_numbers_input)

                        self.box7.clear_widgets()
                        self.box7.add_widget(self.create_map)

                        self.box9.clear_widgets()
                        self.box9.add_widget(self.i1)
                        self.box9.add_widget(self.i2)
                        self.box9.add_widget(self.i3)
                        self.box9.add_widget(self.i4)
                        self.box9.add_widget(self.i5)
                        self.box9.add_widget(self.i6)
                        self.box9.add_widget(self.i7)

                        self.i2.bind(on_press=self.callback_i2_a)
                        self.i5.bind(on_press=self.callback_i5_a)
                        self.k2.bind(on_press=self.callback_k2_a)

                        for i in [self.top, self.box1, self.box2, self.box3,
                                  self.box4, self.box7, self.box8, self.box9,
                                  self.box10, self.box11, self.box12,
                                  self.box13,  self.box14, self.box15,
                                  self.box16]:
                            self.window.add_widget(i)
                    elif file_type == 'ALS':
                        from packages.PESdata_OOP import create_batch_ALS as create_batch
                        self.e1.text = "Processor arguments"
                        self.e2.text = 'DLD bins'
                        self.e3.text = field_text('dld_bins')
                        self.e4.text = 'u.'
                        self.e5.text = 'Bunch selection'
                        self.e6.text = field_text('bunch_selection')
                        self.e7.text = 'u.'

                        self.i1.text = "Delay/Energy ROI"
                        self.i2.text = 'Energy: OFF'
                        self.i4.text = 'eV'
                        self.i5.text = 'Delay: OFF'
                        self.i7.text = 'ps'

                        self.k2.text = 'Time axis'
                        self.l4.text = 'ps/eV'
                        self.l7.text = 'ps/eV'

                        self.window.clear_widgets()

                        self.box1.clear_widgets()
                        self.box1.add_widget(self.directory_label)
                        self.directory_input.size_hint = (1, 0.8)
                        self.box1.add_widget(self.directory_input)

                        self.box2.clear_widgets()
                        self.box2.add_widget(self.run_numbers_label)
                        self.run_numbers_input.size_hint = (1, 0.8)
                        self.box2.add_widget(self.run_numbers_input)
                        
                        self.box5.clear_widgets()
                        self.e1.size_hint = (0.5, 1)
                        for i in [2, 5]:
                            getattr(self, f'e{i}').size_hint = (0.275, 1)
                        for i in [3, 6]:
                            getattr(self, f'e{i}').size_hint = (0.15, 0.7)
                        for i in [4, 7]:
                            getattr(self, f'e{i}').size_hint = (0.075, 1)
                        for i in range(1,8):
                            self.box5.add_widget(getattr(self, f'e{i}'))

                        self.box7.clear_widgets()
                        self.box7.add_widget(self.create_map)
                        self.box7.add_widget(self.map_mode)

                        self.box9.clear_widgets()
                        self.box9.add_widget(self.i1)
                        self.box9.add_widget(self.i2)
                        self.box9.add_widget(self.i3)
                        self.box9.add_widget(self.i4)
                        self.box9.add_widget(self.i5)
                        self.box9.add_widget(self.i6)
                        self.box9.add_widget(self.i7)

                        self.i2.bind(on_press=self.callback_i2)
                        self.i5.bind(on_press=self.callback_i5)
                        self.k2.bind(on_press=self.callback_k2)

                        for i in [self.top, self.box1, self.box2, self.box3,
                                  self.box4, self.box5, self.box7, self.box8,
                                  self.box9, self.box10, self.box11,
                                  self.box12, self.box13,
                                  self.box14, self.box15, self.box16]:
                            self.window.add_widget(i)
                    elif file_type == 'MM':
                        from packages.PESdata_OOP import create_batch_MM as create_batch
                        self.e1.text = "Binning"
                        self.e2.text = 'Dim X step'
                        self.e3.text = field_text('dim_x_step')
                        self.e4.text = 'a.u.'
                        self.e5.text = 'Dim Y step'
                        self.e6.text = field_text('dim_y_step')
                        self.e7.text = 'a.u.'

                        self.i1.text = "Dim X/Dim Y ROI"
                        self.i2.text = 'Dim X: OFF'
                        self.i4.text = 'a.u.'
                        self.i5.text = 'Dim Y: OFF'
                        self.i7.text = 'a.u.'

                        self.k2.text = 'Dim Y'
                        self.l4.text = 'a.u.'
                        self.l7.text = 'a.u.'

                        self.window.clear_widgets()

                        self.box1.clear_widgets()
                        self.box1.add_widget(self.directory_label)
                        self.directory_input.size_hint = (1, 0.8)
                        self.box1.add_widget(self.directory_input)

                        self.box2.clear_widgets()
                        self.box2.add_widget(self.run_numbers_label)
                        self.run_numbers_input.size_hint = (1, 0.8)
                        self.box2.add_widget(self.run_numbers_input)
                        
                        self.box5.clear_widgets()
                        self.e1.size_hint = (0.5, 1)
                        for i in [2, 5, 8]:
                            getattr(self, f'e{i}').size_hint = (0.1833, 1)
                        for i in [3, 6, 9]:
                            getattr(self, f'e{i}').size_hint = (0.1, 0.7)
                        for i in [4, 7, 10]:
                            getattr(self, f'e{i}').size_hint = (0.05, 1)
                        for i in range(1, 11):
                            self.box5.add_widget(getattr(self, f'e{i}'))

                        self.box7.clear_widgets()
                        self.box7.add_widget(self.create_map)
                        self.box7.add_widget(self.hist_mode_label)
                        self.box7.add_widget(self.hist_mode)

                        self.box9.clear_widgets()
                        self.box9.add_widget(self.i1)
                        self.box9.add_widget(self.i2)
                        self.box9.add_widget(self.i3)
                        self.box9.add_widget(self.i4)
                        self.box9.add_widget(self.i5)
                        self.box9.add_widget(self.i6)
                        self.box9.add_widget(self.i7)

                        self.i2.bind(on_press=self.callback_i2_a)
                        self.i5.bind(on_press=self.callback_i5_a)
                        self.k2.bind(on_press=self.callback_k2_a)

                        for i in [self.top, self.box1, self.box2, self.box3,
                                  self.box4, self.box5, self.box6, self.box7,
                                  self.box8, self.box9, self.box10,
                                  self.box11, self.box12, self.box13,
                                  self.box14, self.box15, self.box16]:
                            self.window.add_widget(i)
                    else:
                        from packages.PESdata_OOP import create_batch_WESPE as create_batch
                        self.e1.text = "Binning"
                        self.e2.text = 'Energy step'
                        self.e3.text = field_text('energy_step')
                        self.e4.text = 'eV'
                        self.e5.text = 'Time step'
                        self.e6.text = field_text('time_step')
                        self.e7.text = 'ps'

                        self.i1.text = "Delay/Energy ROI"
                        self.i2.text = 'Energy: OFF'
                        self.i4.text = 'eV'
                        self.i5.text = 'Delay: OFF'
                        self.i7.text = 'ps'

                        self.k2.text = 'Time axis'
                        self.l4.text = 'ps/eV'
                        self.l7.text = 'ps/eV'

                        self.window.clear_widgets()

                        self.box1.clear_widgets()
                        self.box1.add_widget(self.directory_label)
                        self.directory_input.size_hint = (0.8, 0.8)
                        self.box1.add_widget(self.directory_input)
                        self.box1.add_widget(self.DLD_label)

                        self.box2.clear_widgets()
                        self.box2.add_widget(self.run_numbers_label)
                        self.run_numbers_input.size_hint = (0.8, 0.8)
                        self.box2.add_widget(self.run_numbers_input)
                        self.box2.add_widget(self.DLD_toggle)

                        self.box5.clear_widgets()
                        self.e1.size_hint = (0.5, 1)
                        for i in [2, 5]:
                            getattr(self, f'e{i}').size_hint = (0.275, 1)
                        for i in [3, 6]:
                            getattr(self, f'e{i}').size_hint = (0.15, 0.7)
                        for i in [4, 7]:
                            getattr(self, f'e{i}').size_hint = (0.075, 1)
                        for i in range(1,8):
                            self.box5.add_widget(getattr(self, f'e{i}'))

                        self.box7.clear_widgets()
                        self.box7.add_widget(self.create_map)
                        self.box7.add_widget(self.map_mode)

                        self.box9.clear_widgets()
                        self.box9.add_widget(self.i1)
                        self.box9.add_widget(self.i2)
                        self.box9.add_widget(self.i3)
                        self.box9.add_widget(self.i4)
                        self.box9.add_widget(self.i5)
                        self.box9.add_widget(self.i6)
                        self.box9.add_widget(self.i7)

                        self.i2.bind(on_press=self.callback_i2)
                        self.i5.bind(on_press=self.callback_i5)
                        self.k2.bind(on_press=self.callback_k2)

                        for i in [self.top, self.box1, self.box2, self.box3,
                                  self.box4, self.box5, self.box6, self.box7,
                                  self.box8, self.box9, self.box10,
                                  self.box11, self.box12, self.box13,
                                  self.box14, self.box15, self.box16]:
                            self.window.add_widget(i)
                    global create_batch
                    self.sync_toggles()
                    self.refresh_presets()
            self.update_calib_button(self.config.get('file_type'))

            run_numbers = self.run_numbers_input.text.split(',')
            run_numbers = [i.strip() for i in run_numbers]

            self.config['file_dir'] = self.directory_input.text
            self.config['run_numbers'] = self.run_numbers_input.text
            with open('packages/config.json', 'w') as json_file:
                json.dump(self.config, json_file)

            if self.DLD_toggle.state == 'down':
                self.DLD = 'DLD4Q'
            else:
                self.DLD = 'DLD1Q'
            DLD = self.DLD
            self.upload_started = monotonic()
            self.run_in_background(
                self.upload_runs, 'Uploading runs...', 'Upload runs',
                lambda: create_batch(file_dir, run_numbers, DLD=DLD),
                self.show_run_info, 'Unable to open file(s)!')
        except Exception as err:
            report_error('Unable to open file(s)!', err)
            self.upload_runs.text = "Upload runs"

    def show_run_info(self, batch):
        self.batch = batch
        self.needs_compute = False
        try:
            info = run_table(batch, monotonic() - getattr(
                self, 'upload_started', monotonic()))
        except Exception:
            info = None
        if info is None:
            self.show_run_text(batch)
            return
        scale = font_scale()
        size = config.kivy_font_size*scale
        row_height = size*2.1
        orange = '[color=ffa640]'

        def label(text, color=config.kivy_color_white, font=None,
                  background=None, width=None, height=None, halign='left'):
            widget = Label(text=text, markup=True, color=color,
                           font_name=config.kivy_font,
                           font_size=font or config.kivy_font_size,
                           halign=halign, valign='middle', padding=(10, 0))
            widget.bind(size=lambda w, value: setattr(w, 'text_size',
                                                      (value[0], None)))
            if width is not None:
                widget.size_hint = (None, None)
                widget.size = (width, height or row_height)
            if background is not None:
                with widget.canvas.before:
                    Color(*background)
                    rect = Rectangle(pos=widget.pos, size=widget.size)
                widget.bind(pos=lambda w, value: setattr(rect, 'pos', value),
                            size=lambda w, value: setattr(rect, 'size',
                                                          value))
            return widget

        def background(row):
            if row < 0:
                return (0.22, 0.22, 0.22, 1)
            return (0.16, 0.16, 0.16, 1) if row % 2 == 0 else (0.13, 0.13,
                                                                0.13, 1)

        def width(texts):
            longest = max(len(re.sub(r'\[/?[a-z][^\]]*\]', '', t))
                          for t in texts)
            return longest*size*0.55 + 30

        root = BoxLayout(orientation='vertical', padding=18, spacing=10)
        root.add_widget(label(info['header'], config.kivy_color_title,
                              config.kivy_font_size_title))
        checks = GridLayout(cols=3, spacing=12, size_hint_y=0.75)
        for ok, text in info['checks']:
            box = BoxLayout(spacing=8)
            mark = label('OK' if ok else '!', (0.1, 0.1, 0.1, 1),
                         config.kivy_font_size*0.8,
                         (0.35, 0.85, 0.55, 1) if ok else (1, 0.65, 0.25, 1),
                         halign='center')
            mark.size_hint_x = 0.12
            box.add_widget(mark)
            box.add_widget(label(text, (0.35, 0.85, 0.55, 1) if ok
                                 else (1, 0.65, 0.25, 1)))
            checks.add_widget(box)
        root.add_widget(checks)

        names = info['runs']
        name_width = width(['Run'] + names)
        height = (row_height + 2)*(len(names) + 1)
        frozen = GridLayout(cols=1, spacing=(0, 2), size_hint=(None, None),
                            width=name_width, height=height)
        frozen.add_widget(label('[b]Run[/b]', config.kivy_color_title,
                                background=background(-1), width=name_width))
        for row, (name, run) in enumerate(zip(names, batch.batch_list)):
            button = Button(text=f'[u]{name}[/u]', markup=True,
                            font_name=config.kivy_font,
                            font_size=config.kivy_font_size,
                            background_normal='',
                            background_color=background(row),
                            size_hint=(None, None),
                            size=(name_width, row_height))
            button.bind(on_press=lambda w, run=run, name=name:
                        self.show_run_details(name, run))
            frozen.add_widget(button)
        columns = info['columns']
        widths = [width([title] + cells) for title, cells in columns]
        table = GridLayout(cols=len(columns), spacing=(0, 2),
                           size_hint=(None, None), width=sum(widths),
                           height=height)
        for (title, cells), column_width in zip(columns, widths):
            table.add_widget(label(f'[b]{title}[/b]', config.kivy_color_title,
                                   background=background(-1),
                                   width=column_width))
        for row in range(len(names)):
            for (title, cells), column_width in zip(columns, widths):
                table.add_widget(label(cells[row], background=background(row),
                                       width=column_width))
        bar = 14
        table_box = BoxLayout(orientation='vertical', size_hint=(None, None),
                              width=table.width, height=height + bar)
        table_box.add_widget(table)
        table_box.add_widget(Widget(size_hint=(None, None), height=bar))
        frozen_box = BoxLayout(orientation='vertical', size_hint=(None, None),
                               width=name_width, height=height + bar)
        frozen_box.add_widget(frozen)
        frozen_box.add_widget(Widget(size_hint=(None, None), height=bar))
        scroll = ScrollView(bar_width=10, bar_color=(0, 1, 0.81, 0.9),
                            bar_inactive_color=(0, 1, 0.81, 0.5),
                            scroll_type=['bars', 'content'])
        scroll.add_widget(table_box)
        frozen_scroll = ScrollView(do_scroll_x=False, do_scroll_y=False,
                                   bar_width=0, size_hint_x=None,
                                   width=name_width)
        frozen_scroll.add_widget(frozen_box)
        scroll.bind(scroll_y=lambda w, value: setattr(frozen_scroll,
                                                      'scroll_y', value))
        line = BoxLayout(size_hint_y=4)
        line.add_widget(frozen_scroll)
        line.add_widget(scroll)
        root.add_widget(line)
        root.add_widget(label('Scroll the table for more runs and columns'
                              ' \u00b7 click a run for its full details.',
                              (0.6, 0.6, 0.6, 1),
                              config.kivy_font_size*0.85))
        buttons = BoxLayout(size_hint_y=0.7, spacing=12)
        close = Button(text='Close', bold=True,
                       background_color=config.kivy_color_button,
                       font_name=config.kivy_font,
                       font_size=config.kivy_font_size_title,
                       color=config.kivy_color_white, size_hint_x=0.75)
        copy = Button(text='Copy', bold=True,
                      background_color=config.kivy_color_button,
                      font_name=config.kivy_font,
                      font_size=config.kivy_font_size_title,
                      color=config.kivy_color_white, size_hint_x=0.25)

        def copy_table(instance):
            Clipboard.copy(info['text'])
            copy.text = 'Copied'
            Clock.schedule_once(lambda dt: setattr(copy, 'text', 'Copy'), 2)

        copy.bind(on_press=copy_table)
        buttons.add_widget(close)
        buttons.add_widget(copy)
        root.add_widget(buttons)
        popup = Popup(title='Run info', content=root, size_hint=(0.85, 0.72),
                      title_font=config.kivy_font,
                      title_size=config.kivy_font_size_title)
        close.bind(on_press=popup.dismiss)
        popup.open()

    def show_run_details(self, name, run):
        sections = run_details(run)
        if sections is None:
            sections = [('Details', [(line, '') for line in
                                     str(getattr(run, 'info', '')).split('\n')])]
        size = config.kivy_font_size*font_scale()
        row_height = size*1.9

        def label(text, color=config.kivy_color_white, font=None,
                  halign='left', bold=False):
            widget = Label(text=text, markup=True, color=color, bold=bold,
                           font_name=config.kivy_font,
                           font_size=font or config.kivy_font_size,
                           halign=halign, valign='middle', padding=(10, 0),
                           size_hint_y=None, height=row_height)
            widget.bind(size=lambda w, value: setattr(w, 'text_size',
                                                      (value[0], None)))
            widget.bind(texture_size=lambda w, value: setattr(
                w, 'height', max(row_height, value[1] + size*0.6)))
            return widget

        def cell(text, width, row, color=config.kivy_color_white):
            widget = Label(text=text, markup=True, color=color,
                           font_name=config.kivy_font,
                           font_size=config.kivy_font_size, halign='left',
                           valign='middle', padding=(10, 0),
                           size_hint=(None, None),
                           size=(width, row_height))
            widget.text_size = widget.size
            shade = (0.22, 0.22, 0.22, 1) if row < 0 else (
                (0.16, 0.16, 0.16, 1) if row % 2 == 0 else (0.13, 0.13, 0.13, 1))
            with widget.canvas.before:
                Color(*shade)
                rect = Rectangle(pos=widget.pos, size=widget.size)
            widget.bind(pos=lambda w, value: setattr(rect, 'pos', value))
            return widget

        def make_card(title, rows):
            card = GridLayout(cols=2, spacing=(0, 2), size_hint_y=None,
                              padding=(6, 6, 6, 10))
            card.bind(minimum_height=card.setter('height'))
            with card.canvas.before:
                Color(0.2, 0.2, 0.2, 1)
                rect = Rectangle(pos=card.pos, size=card.size)
            card.bind(pos=lambda w, value: setattr(rect, 'pos', value),
                      size=lambda w, value: setattr(rect, 'size', value))
            card.add_widget(label(f'[b]{title}[/b]', config.kivy_color_title,
                                  config.kivy_font_size_title*0.9))
            card.add_widget(label(''))
            for key, value in rows:
                card.add_widget(label(key, (0.7, 0.7, 0.7, 1)))
                card.add_widget(label(value))
            return card

        columns = [GridLayout(cols=1, spacing=14, size_hint_y=None)
                   for i in range(2)]
        for column in columns:
            column.bind(minimum_height=column.setter('height'))
        heights = [0, 0]
        for title, rows in sections:
            k = heights.index(min(heights))
            columns[k].add_widget(make_card(title, rows))
            heights[k] += len(rows) + 2
        grid = BoxLayout(spacing=14, size_hint_y=None)

        def fit(*args):
            grid.height = max(column.height for column in columns)
            for column in columns:
                column.y = grid.top - column.height

        for column in columns:
            holder = RelativeLayout()
            holder.add_widget(column)
            holder.bind(size=lambda w, value, c=column: setattr(c, 'width',
                                                                 value[0]))
            column.bind(height=lambda w, value, h=holder: setattr(
                w, 'y', h.height - value))
            holder.bind(height=lambda w, value, c=column: setattr(
                c, 'y', value - c.height))
            column.bind(height=fit)
            grid.add_widget(holder)
        scroll = ScrollView(bar_width=10, bar_color=(0, 1, 0.81, 0.9),
                            bar_inactive_color=(0, 1, 0.81, 0.5),
                            scroll_type=['bars', 'content'], size_hint_y=9)
        scroll.add_widget(grid)
        content = BoxLayout(orientation='vertical', padding=18, spacing=12)
        content.add_widget(scroll)
        head = data_preview(run)
        if head is not None:
            titles, rows = head
            scroll.size_hint_y = 6
            content.add_widget(Label(
                text=f'[b]Data preview[/b]  [color=999999](first {len(rows)} '
                     f'rows of {int(run.e_num):,})[/color]',
                markup=True, font_name=config.kivy_font,
                font_size=config.kivy_font_size_title*0.9,
                color=config.kivy_color_title, halign='left',
                valign='middle', size_hint_y=0.7,
                text_size=(None, None)))
            content.children[0].bind(size=lambda w, value: setattr(
                w, 'text_size', value))
            widths = [max(len(t) for t in [title] + [row[k] for row in rows])
                      * size*0.55 + 30 for k, title in enumerate(titles)]
            table = GridLayout(cols=len(titles), spacing=(0, 2),
                               size_hint=(None, None), width=sum(widths),
                               height=(row_height + 2)*(len(rows) + 1) + 14)
            for k, title in enumerate(titles):
                table.add_widget(cell(f'[b]{title}[/b]', widths[k], -1,
                                      config.kivy_color_title))
            for r, row in enumerate(rows):
                for k, value in enumerate(row):
                    table.add_widget(cell(value, widths[k], r))
            preview = ScrollView(bar_width=10, bar_color=(0, 1, 0.81, 0.9),
                                 bar_inactive_color=(0, 1, 0.81, 0.5),
                                 scroll_type=['bars', 'content'],
                                 size_hint_y=5)
            preview.add_widget(table)
            content.add_widget(preview)
        buttons = BoxLayout(spacing=12)
        close = Button(text='Close', bold=True,
                       background_color=config.kivy_color_button,
                       font_name=config.kivy_font,
                       font_size=config.kivy_font_size_title,
                       color=config.kivy_color_white, size_hint_x=0.75)
        copy = Button(text='Copy', bold=True,
                      background_color=config.kivy_color_button,
                      font_name=config.kivy_font,
                      font_size=config.kivy_font_size_title,
                      color=config.kivy_color_white, size_hint_x=0.25)

        def copy_details(instance):
            lines = [f'Run {name}']
            for title, rows in sections:
                lines += ['', title] + [f'{key}\t{plain_text(value)}'
                                        for key, value in rows]
            preview = data_preview(run)
            if preview is not None:
                lines += ['', 'Data preview', '\t'.join(preview[0])]
                lines += ['\t'.join(plain_text(v) for v in row)
                          for row in preview[1]]
            Clipboard.copy('\n'.join(lines))
            copy.text = 'Copied'
            Clock.schedule_once(lambda dt: setattr(copy, 'text', 'Copy'), 2)

        copy.bind(on_press=copy_details)
        buttons.add_widget(close)
        buttons.add_widget(copy)
        content.add_widget(buttons)
        popup = Popup(title=f'Run {name}', content=content,
                      size_hint=(0.8, 0.9), title_font=config.kivy_font,
                      title_size=config.kivy_font_size_title)
        close.bind(on_press=popup.dismiss)
        popup.open()

    def show_run_text(self, batch):
        Popup_run_info = BoxLayout(orientation='vertical', spacing=1)
        Popup_output = batch.short_info + batch.full_info
        length = Popup_output.count('\n')/7

        Run_info = Label(text=Popup_output,
                         font_size=config.kivy_font_size_title,
                         color=config.kivy_color_white,
                         font_name=config.kivy_font,
                         size_hint_y=0.25*length
                         )

        Run_info_scroll = ScrollView()
        Run_info_scroll.add_widget(Run_info)
        Popup_run_info.add_widget(Run_info_scroll)

        close_button = Button(
                          text="Close",
                          bold=True,
                          background_color=config.kivy_color_button,
                          font_name=config.kivy_font,
                          font_size=config.kivy_font_size_title,
                          color=config.kivy_color_white,
                          size_hint=(1, 0.1),
                          pos_hint={"center_x": 0.5, "center_y": 0.5}
                          )
        Popup_run_info.add_widget(close_button)

        popupWindow = Popup(title="Run info",
                            content=Popup_run_info)
        close_button.bind(on_press=lambda x: popupWindow.dismiss())
        popupWindow.open()
        self.batch = batch
        self.needs_compute = False

    def callback_2_0(self, instance):
        if not self.busy:
            self.create_map.text = 'Loading...'

    def callback_2(self, instance):
        if self.busy:
            if self.busy_button is self.create_map:
                self.cancel_job()
            return
        try:
            config = json.dumps(self.config)
            config = json.loads(config,
                                object_hook=lambda d: SimpleNamespace(**d))
        except:
            pass
        try:
            filters = []
            if self.f2.state == 'down':
                B_range = self.f3.text.split(',')
                B_range = [float(i) for i in B_range]
                filters.append((B_range, 'MacroBunch'))

            if self.f5.state == 'down':
                if config.file_type == 'MM' or config.file_type == 'WESPE':
                    dims = self.f6.text.split(';')
                    for j in dims:
                        i_vals = j.split(',')
                        B_type = i_vals[0]
                        B_range = i_vals[1:]
                        B_range = [float(k) for k in B_range]
                        filters.append((B_range, B_type))
                else:
                    B_range = self.f6.text.split(',')
                    B_range = [float(i) for i in B_range]
                    filters.append((B_range, 'MicroBunch'))

            # Input for WESPE
            try:
                energy_step = float(self.e3.text)
                delay_step = float(self.e6.text)
            except:
                pass
            t0 = float(self.d3.text)

            # Input for ALS
            # Bunch selection
            try:
                bunch_sel = int(self.e6.text)
            except ValueError:
                bunch_sel = self.e6.text
            try:
                DLD_t_res = int(self.e3.text)
            except ValueError:
                DLD_t_res = self.e3.text

            if self.map_mode.state == 'down':
                ordinate = 'MB_ID'
                delay_step = 1
            else:
                ordinate = 'delay'

            if config.file_type == 'MM':
                ordinate = self.hist_mode.text
                z_step = float(self.e9.text)
            set_BE = self.d5.state == 'down'
            use_t0 = self.d2.state == 'down'
            batch = self.batch

            def compute():
                self.needs_compute = True
                for i in batch.batch_list:
                    for B_range, B_type in filters:
                        i.Bunch_filter(B_range, B_type=B_type)
                step_z = z_step if config.file_type == 'MM' else None
                if config.file_type == 'MM' and 'm' in ordinate:
                    start = int(min(np.nanmin(i.B_ID)
                                    for i in batch.batch_list))
                    print(f'***MacroBunch ID axis starts at train {start}***')
                    for i in batch.batch_list:
                        i.m_start = start
                        i.B_ID_rel = (np.asarray(i.B_ID, dtype=float)
                                      - start)
                        i.unit_dict['m'] = [f'MacroBunch ID - {start}',
                                            f'Alt MacroBunch ID - {start}',
                                            'units', 'B_ID_rel']
                z_absolute = False
                if (config.file_type == 'MM' and len(ordinate) > 2
                        and z_step >= 100):
                    values = [getattr(i, i.unit_dict[ordinate[2]][3])
                              for i in batch.batch_list]
                    z_min = min(np.nanmin(v) for v in values)
                    z_max = max(np.nanmax(v) for v in values)
                    step_z = np.around((z_max - z_min)/z_step, 3)
                    z_absolute = True
                for i in batch.batch_list:
                    self.check_cancel()
                    if config.file_type == 'MM':
                        i.create_map(energy_step, delay_step, step_z,
                                     ordinate=ordinate,
                                     save=save_nc_mode(config),
                                     z_absolute=z_absolute)
                    elif config.file_type == 'WESPE':
                        i.create_map(energy_step, delay_step,
                                     ordinate=ordinate,
                                     save=save_nc_mode(config))
                    elif config.file_type == 'ALS':
                        i.create_map(ordinate=ordinate, bunch_sel=bunch_sel,
                                     DLD_t_res=DLD_t_res,
                                     save=save_nc_mode(config))
                    else:
                        i.create_map()
                    if set_BE:
                        i.set_BE()

                self.check_cancel()
                batch.tof_calibration = (active_calibration()
                                         if config.file_type == 'MM'
                                         else None)
                batch.create_map()
                if use_t0:
                    batch.time_zero(t0)
                if use_t0:
                    try:
                        batch.create_dif_map(
                            float(dif_text(config.file_type, True)))
                    except ValueError:
                        pass

                if config.file_type == 'WESPE':
                    batch.ROI([0, batch.en_threshold], 'Dim_x')
                self.needs_compute = False

            julia_mode = (os.path.isfile(str(getattr(config, 'jpath', '')))
                          and find_spec('julia') is not None)
            self.run_in_background(
                self.create_map, 'Computing histogram...',
                'Compute histogram', compute,
                lambda result: self.plot_histogram(config),
                'Unable to compute the array!', cancel='after_run',
                background=not julia_mode)
        except Exception as err:
            report_error('Unable to compute the array!', err)
            self.create_map.text = "Compute histogram"

    def show_static_slices(self):
        if len(getattr(self.batch, 'static_cut_list', [])) == 0:
            return False
        if self.batch.Map_2D.ndim != 2:
            return False
        ordinate = str(getattr(self.batch, 'ordinate', 'delay')).strip().lower()
        return ordinate in ('delay', 'td')

    def plot_histogram(self, config):
        if config.matplotlib == 'qt':
            get_ipython().run_line_magic('matplotlib', 'qt')
            self.dpi = config.dpi/config.dpi_scale
            self.fig_width = config.fig_width*1.5
            self.fig_height = config.fig_height*1.5
        else:
            self.dpi = config.dpi
            self.fig_width = config.fig_width
            self.fig_height = config.fig_height
        if self.show_static_slices():
            try:
                self.cut = map_cut(self.batch, self.batch.static_cut_list,
                                   [0.5], 'Dim_y')
                if np.mean(self.cut.cuts) != 0:
                    self.cut.norm_01()
                plot = plot_files([self.batch, self.cut], dpi=self.dpi,
                                  fig_width=self.fig_width,
                                  fig_height=self.fig_height)
                plot.span_plot(self.cut)
                plot.legend_plot()
                self.batch.static_cut_list_s = [str(i) for i in self.batch.static_cut_list]
                self.batch.static_cut_list_s = ','.join(self.batch.static_cut_list_s)
                self.l3.text = self.batch.static_cut_list_s
            except KeyError:
                plot_files(self.batch, dpi=self.dpi,
                           fig_width=self.fig_width,
                           fig_height=self.fig_height)
        else:
            self.batch.Map_2D_plot = self.batch.Map_2D
            plot_files(self.batch, dpi=self.dpi,
                       fig_width=self.fig_width,
                       fig_height=self.fig_height)
        if config.matplotlib != 'qt':
            plt.show()

        with open('packages/config.json', 'r') as json_file:
            self.config = json.load(json_file)
        self.config['t_zero'] = self.d3.text
        with open('packages/config.json', 'w') as json_file:
            json.dump(self.config, json_file)

    def callback_3_0(self, instance):
        self.create_plot.text = 'Loading...'

    def callback_3(self, instance):
        if self.histogram_outdated(self.create_plot, "Create visualization"):
            return
        try:
            config = json.dumps(self.config)
            config = json.loads(config,
                                object_hook=lambda d: SimpleNamespace(**d))
        except:
            pass
        try:
            self.dpi = config.dpi
            self.fig_width = config.fig_width
            self.fig_height = config.fig_height
            if self.create_plot_mode.state == 'down':
                if config.matplotlib == 'qt':
                    get_ipython().run_line_magic('matplotlib', 'inline')
            else:
                if config.matplotlib == 'qt':
                    get_ipython().run_line_magic('matplotlib', 'qt')
                    self.dpi = config.dpi/config.dpi_scale
                    self.fig_width = config.fig_width*1.5
                    self.fig_height = config.fig_height*1.5

            self.batch.Map_2D_plot = self.batch.Map_2D

            if self.j2.state == 'down':
                self.batch.norm_total_e()

            if self.h2.state == 'down':
                try:
                    self.batch.set_T0()
                except KeyError:
                    pass
            else:
                self.batch.set_Tds()

            if self.h4.state == 'down':
                self.batch.set_KE()
            else:
                self.batch.set_BE()

            if self.h3.state == 'down':
                if self.batch.Map_2D.ndim < 3:
                    self.batch.create_dif_map(**reference_rows(
                        self.h2.state == 'down', float(self.h6.text)))
                    self.batch.set_dif_map()

            if self.j3.state == 'down':
                self.batch.norm_01()

            if self.j4.state == 'down':
                self.batch.norm_11()

            if self.i2.state == 'down':
                ROI_E = self.i3.text.split(',')
                try:
                    ROI_E = [float(i) for i in ROI_E]
                except ValueError:
                    ROI_E = self.batch.Map_2D.coords['Dim_x']
                    ROI_E = ROI_E.values
                    ROI_E = [np.min(ROI_E), np.max(ROI_E)]
                self.batch.ROI(ROI_E, 'Dim_x')

            if self.i5.state == 'down':
                ROI_D = self.i6.text.split(',')
                try:
                    ROI_D = [float(i) for i in ROI_D]
                except ValueError:
                    ROI_D = self.batch.Map_2D.coords['Delay']
                    ROI_D = ROI_D.values
                    ROI_D = [np.min(ROI_D), np.max(ROI_D)]
                    print(ROI_D)
                self.batch.ROI(ROI_D, 'Dim_y')
                
            if self.h3.state == 'down' and self.batch.Map_2D.ndim > 2:
                plot_files(self.batch, dpi=self.dpi,
                           fig_width=self.fig_width,
                           fig_height=self.fig_height,
                           dif_3D=True)
            else:
                plot_files(self.batch, dpi=self.dpi,
                           fig_width=self.fig_width,
                           fig_height=self.fig_height)

            if self.create_plot_mode.state == 'down':
                path = self.directory_input.text.strip() + os.sep
                path = path + 'fig_output' + os.sep
                if os.path.isdir(path) is False:
                    os.mkdir(path)
                ts = calendar.timegm(gmtime())
                date_time = datetime.fromtimestamp(ts)
                str_date_time = date_time.strftime("%d.%m.%Y_%H-%M-%S")
                plt.tight_layout()
                plt.savefig(f'{path}Fig_{str_date_time}.png', dpi=self.dpi,
                            bbox_inches="tight")
                if config.matplotlib != 'qt':
                    plt.show()
            else:
                if config.matplotlib != 'qt':
                    plt.show()

            self.create_plot.text = "Create visualization"

            with open('packages/config.json', 'r') as json_file:
                self.config = json.load(json_file)
            self.config['en_ROI'] = self.i3.text
            self.config['t_ROI'] = self.i6.text
            with open('packages/config.json', 'w') as json_file:
                json.dump(self.config, json_file)
        except Exception as err:
            report_error('Unable to create the visualization!', err)
            self.create_plot.text = "Create visualization"

    def callback_4_0(self, instance):
        self.create_cut_plot.text = 'Loading...'

    def slice_options(self):
        buttons = {'norm_01': self.m2, 'norm_11': self.m3,
                   'savgol_smooth': self.m4, 'derivative': self.m5,
                   'align_cuts': self.k7, 'dif_plot': self.k3,
                   'waterfall': self.k4}
        return [name for name, button in buttons.items()
                if button.state == 'down']

    def build_cut(self, batch, positions, deltas, axis, options,
                  correlate=None, slopes=None, family='slices', source=None):
        cut = map_cut(batch, positions, deltas, axis, slopes=slopes)
        if correlate is not None:
            correlate(cut)
        self.memory_snapshot(cut, family)
        self.join_memory(cut, source)
        for name in options:
            getattr(cut, name)()
        return cut

    def slices_moved(self, cut):
        self.cut = cut
        text = ','.join(f'{position:g}' for position in cut.positions)
        Clock.schedule_once(lambda dt: setattr(self.l3, 'text', text))

    def callback_4(self, instance):
        if self.histogram_outdated(self.create_cut_plot, "Make slices"):
            return
        try:
            config = json.dumps(self.config)
            config = json.loads(config,
                                object_hook=lambda d: SimpleNamespace(**d))
        except:
            pass
        try:
            self.dpi = config.dpi
            self.fig_width = config.fig_width
            self.fig_height = config.fig_height
            if self.create_cut_plot_mode.state == 'down':
                if config.matplotlib == 'qt':
                    get_ipython().run_line_magic('matplotlib', 'inline')
            else:
                if config.matplotlib == 'qt':
                    get_ipython().run_line_magic('matplotlib', 'qt')
                    self.dpi = config.dpi/config.dpi_scale
                    self.fig_width = config.fig_width*1.5
                    self.fig_height = config.fig_height*1.5

            if self.k2.state == 'down':
                axis = 'Dim_y'
            else:
                axis = 'Dim_x'

            if self.k5.state == 'down':
                add_map = True
            else:
                add_map = False

            positions = self.l3.text.split(',')

            # correlation part 1
            cc_total_trigger = False
            if positions[0].lower() == 'cc':
                cc_trigger = True
                try:
                    positions[1]
                    try:
                        b_sel = [int(i) for i in positions[1:]]
                        if len(b_sel) == 1:
                            b_sel = b_sel[0]
                    except ValueError:
                        b_sel = positions[1]
                except IndexError:
                    b_sel = None
                positions = 'Main'
            elif positions[0].lower() == 'ccp':
                cc_trigger = True
                positions = 'Main'
                b_sel = 'prev'
            elif positions[0].strip().lower() == 'cci':
                cc_trigger = True
                values = [float(i) for i in positions[1:] if i.strip()]
                if len(values) > 1:
                    raise ValueError('Use cci or cci,value, e.g. cci,-0.5')
                cci_below = values[0] if values else None
                positions = 'Main'
                b_sel = 'cci'
            elif positions[0].lower() == 'cct':
                cc_trigger = True
                try:
                    positions[1]
                    try:
                        b_sel = [int(i) for i in positions[1:]]
                        if len(b_sel) == 1:
                            b_sel = b_sel[0]
                    except ValueError:
                        b_sel = positions[1]
                except IndexError:
                    b_sel = None
                positions = 'Main'
                cc_total_trigger = True
            elif positions[0].strip().lower() == 'max':
                cc_trigger = True
                b_sel = 'max'
                values = [float(i) for i in positions[1:] if i.strip()]
                if len(values) not in (0, 1, 3, 4):
                    raise ValueError('Use max, max,top%, max,top%,start,end '
                                     'or max,top%,start,end,shift, '
                                     'e.g. max,10,100,105,0.05')
                top = values[0]/100 if values else 0.1
                peak_args = (list(values[1:4]) + [None, None, 0.0][
                    len(values[1:4]):] + [top])
                positions = 'Main'
            else:
                cc_trigger = False

            try:
                positions = [float(i) for i in positions]
            except ValueError:
                positions = ','.join(positions)
                positions = self.batch.t0_cut(positions, axis=axis)

            deltas = self.l6.text.split(',')
            try:
                deltas = [float(i) for i in deltas]
            except ValueError:
                deltas = []

            correlate = None
            if cc_trigger is True:
                if b_sel == 'max':
                    def correlate(cut):
                        cut.peak_track(*peak_args)
                elif cc_total_trigger is True:
                    def correlate(cut):
                        cut.correlate_total(b_sel=b_sel)
                elif b_sel == 'cci':
                    def correlate(cut):
                        cut.correlate_i(**reference_rows(
                            self.h2.state == 'down', cci_below))
                else:
                    def correlate(cut):
                        cut.correlate_b(b_sel=b_sel)
            batch = self.batch
            options = self.slice_options()
            family = self.l3.text.split(',')[0].strip().lower()
            family = family if family in MEMORY_KEYWORDS else 'slices'
            self.cut = self.build_cut(batch, positions, deltas, axis, options,
                                      correlate, family=family)

            if add_map is True and cc_trigger is False:
                plot = plot_files([self.batch, self.cut], dpi=self.dpi,
                                  fig_width=self.fig_width,
                                  fig_height=self.fig_height)
                plot.span_plot(self.cut)
                if self.create_cut_plot_mode.state != 'down':
                    slice_dragger(plot, self.cut,
                                  lambda p, d, k: self.build_cut(
                                      batch, p, d, axis, options, slopes=k,
                                      family=family,
                                      source=getattr(plot.fig, 'memory_id',
                                                     None)),
                                  self.slices_moved,
                                  legend=self.k6.state == 'down')
            else:
                plot = plot_files(self.cut, dpi=self.dpi,
                                  fig_width=self.fig_width,
                                  fig_height=self.fig_height)

            if self.k6.state == 'down':
                plot.legend_plot()
            self.attach_memory(plot.fig, plot, options)

            if self.create_cut_plot_mode.state == 'down':
                path = self.directory_input.text.strip() + os.sep
                path = path + 'fig_output' + os.sep
                if os.path.isdir(path) is False:
                    os.mkdir(path)
                ts = calendar.timegm(gmtime())
                date_time = datetime.fromtimestamp(ts)
                str_date_time = date_time.strftime("%d.%m.%Y_%H-%M-%S")
                plt.tight_layout()
                plt.savefig(f'{path}Fig_{str_date_time}.png', dpi=self.dpi,
                            bbox_inches="tight")
                if config.matplotlib != 'qt':
                    plt.show()
            else:
                if config.matplotlib != 'qt':
                    plt.show()

            self.create_cut_plot.text = "Make slices"

            with open('packages/config.json', 'r') as json_file:
                self.config = json.load(json_file)
            self.config['cut_pos'] = self.l3.text
            self.config['cut_width'] = self.l6.text
            with open('packages/config.json', 'w') as json_file:
                json.dump(self.config, json_file)
        except Exception as err:
            report_error('Unable to make the slices!', err)
            self.create_cut_plot.text = "Make slices"

    def callback_5_0(self, instance):
        self.create_cut_fit_plot.text = 'Loading...'

    def callback_5(self, instance):
        if self.histogram_outdated(self.create_cut_fit_plot, "Fit"):
            return
        try:
            config = json.dumps(self.config)
            config = json.loads(config,
                                object_hook=lambda d: SimpleNamespace(**d))
        except:
            pass
        try:
            self.dpi = config.dpi
            self.fig_width = config.fig_width
            self.fig_height = config.fig_height
            if self.create_cut_plot_mode.state == 'down':
                if config.matplotlib == 'qt':
                    get_ipython().run_line_magic('matplotlib', 'inline')
            else:
                if config.matplotlib == 'qt':
                    get_ipython().run_line_magic('matplotlib', 'qt')
                    self.dpi = config.dpi/config.dpi_scale
                    self.fig_width = config.fig_width*1.5
                    self.fig_height = config.fig_height*1.5

            if self.k2.state == 'down':
                axis = 'Dim_y'
            else:
                axis = 'Dim_x'

            if self.k5.state == 'down':
                add_map = True
            else:
                add_map = False

            positions = self.l3.text.split(',')

            # correlation part 1
            cc_total_trigger = False
            if positions[0].lower() == 'cc':
                cc_trigger = True
                try:
                    positions[1]
                    try:
                        b_sel = [int(i) for i in positions[1:]]
                        if len(b_sel) == 1:
                            b_sel = b_sel[0]
                    except ValueError:
                        b_sel = positions[1]
                except IndexError:
                    b_sel = None
                positions = 'Main'
            elif positions[0].lower() == 'ccp':
                cc_trigger = True
                positions = 'Main'
                b_sel = 'prev'
            elif positions[0].strip().lower() == 'cci':
                cc_trigger = True
                values = [float(i) for i in positions[1:] if i.strip()]
                if len(values) > 1:
                    raise ValueError('Use cci or cci,value, e.g. cci,-0.5')
                cci_below = values[0] if values else None
                positions = 'Main'
                b_sel = 'cci'
            elif positions[0].lower() == 'cct':
                cc_trigger = True
                try:
                    positions[1]
                    try:
                        b_sel = [int(i) for i in positions[1:]]
                        if len(b_sel) == 1:
                            b_sel = b_sel[0]
                    except ValueError:
                        b_sel = positions[1]
                except IndexError:
                    b_sel = None
                positions = 'Main'
                cc_total_trigger = True
            else:
                cc_trigger = False

            try:
                positions = [float(i) for i in positions]
            except ValueError:
                positions = ','.join(positions)
                positions = self.batch.t0_cut(positions, axis=axis)

            deltas = self.l6.text.split(',')
            try:
                deltas = [float(i) for i in deltas]
            except ValueError:
                deltas = []

            self.cut = map_cut(self.batch, positions, deltas, axis)
            # correlation part 2
            if cc_trigger is True:
                if cc_total_trigger is True:
                    self.cut.correlate_total(b_sel=b_sel)
                else:
                    if b_sel == 'cci':
                        self.cut.correlate_i(**reference_rows(
                            self.h2.state == 'down', cci_below))
                    else:
                        self.cut.correlate_b(b_sel=b_sel)
            family = self.l3.text.split(',')[0].strip().lower()
            family = family if family in MEMORY_KEYWORDS else 'slices'
            self.memory_snapshot(self.cut, family)
            self.join_memory(self.cut)
            fit_options = [name for name, button in [
                ('norm_01', self.m2), ('norm_11', self.m3),
                ('savgol_smooth', self.m4), ('derivative', self.m5)]
                if button.state == 'down']
            for name in fit_options:
                getattr(self.cut, name)()
            self.cut.make_fit(option_value(FIT_OPTIONS, self.fit_type.text))

            if add_map is True and cc_trigger is False:
                plot = plot_files([self.batch, self.cut], dpi=self.dpi,
                                  fig_width=self.fig_width,
                                  fig_height=self.fig_height)
                plot.legend_plot()
                plot.span_plot(self.cut)
            else:
                plot = plot_files(self.cut, dpi=self.dpi,
                                  fig_width=self.fig_width,
                                  fig_height=self.fig_height)
                plot.legend_plot()
            self.attach_memory(plot.fig, plot, fit_options,
                               option_value(FIT_OPTIONS,
                                            self.fit_type.text))

            if self.create_cut_plot_mode.state == 'down':
                path = self.directory_input.text.strip() + os.sep
                path = path + 'fig_output' + os.sep
                if os.path.isdir(path) is False:
                    os.mkdir(path)
                ts = calendar.timegm(gmtime())
                date_time = datetime.fromtimestamp(ts)
                str_date_time = date_time.strftime("%d.%m.%Y_%H-%M-%S")
                plt.tight_layout()
                plt.savefig(f'{path}Fig_{str_date_time}.png', dpi=self.dpi,
                            bbox_inches="tight")
                if config.matplotlib != 'qt':
                    plt.show()
            else:
                if config.matplotlib != 'qt':
                    plt.show()

            self.create_cut_fit_plot.text = "Fit"
        except Exception as err:
            report_error('The fit did not work!', err)
            self.create_cut_fit_plot.text = "Fit"

    def fit_type_callback(self, instance, value):
        stored = read_config()
        stored['fit_type'] = option_value(FIT_OPTIONS, value)
        with open('packages/config.json', 'w') as json_file:
            json.dump(stored, json_file)
        if isinstance(getattr(self, 'config', None), dict):
            self.config['fit_type'] = stored['fit_type']

    def save_map_format_callback(self, instance, value):
        with open('packages/config.json', 'r') as json_file:
            self.config = json.load(json_file)
        self.config['map_export_format'] = value
        with open('packages/config.json', 'w') as json_file:
            json.dump(self.config, json_file)

    def callback_save_map(self, instance):
        if self.busy or self.histogram_outdated():
            return
        save = {'.dat': self.batch.save_map_dat,
                '.ibw': self.batch.save_map_ibw,
                '.tiff': self.batch.save_map_tiff}[self.save_map_format.text]
        self.busy = True
        for b in self.action_buttons:
            if b is not instance:
                b.disabled = True
        normal = instance.background_normal
        instance.background_normal = instance.background_down
        instance.text = 'Saving...'
        Clock.unschedule(self.reset_save_text)

        def finish(failed):
            for b in self.action_buttons:
                b.disabled = False
            instance.background_normal = normal
            instance.text = 'Failed' if failed else 'Saved'
            self.busy = False
            self.reset_save_text = lambda dt: setattr(instance, 'text', 'Save')
            Clock.schedule_once(self.reset_save_text, 2)

        def worker():
            try:
                save()
            except Exception as err:
                report_error('Saving failed.', err)
                Clock.schedule_once(lambda dt: finish(True))
                return
            Clock.schedule_once(lambda dt: finish(False))

        threading.Thread(target=worker, daemon=True).start()

    def callback_save_cut_dat(self, instance):
        try:
            self.cut.save_cut_dat()
        except Exception as err:
            report_error('Unable to save the slices!', err)

    def settings_popup_callback(self, instance):
        with open('packages/config.json', 'r') as json_file:
            self.config = json.load(json_file)
        config = json.dumps(self.config)
        config = json.loads(config, object_hook=lambda d: SimpleNamespace(**d))

        Settings_window = BoxLayout(orientation='vertical',
                                    spacing=10, padding=5,
                                    size_hint=(0.5, 1))
        box0 = BoxLayout(orientation='horizontal', size_hint=(0.8, 1),
                         pos_hint={"center_x": 0.5, "center_y": 0.5})
        box1 = BoxLayout(orientation='horizontal', size_hint=(0.8, 1),
                         pos_hint={"center_x": 0.5, "center_y": 0.5})
        box2 = BoxLayout(orientation='horizontal', size_hint=(0.8, 1),
                         pos_hint={"center_x": 0.5, "center_y": 0.5})
        box3 = BoxLayout(orientation='horizontal', size_hint=(0.8, 1),
                         pos_hint={"center_x": 0.5, "center_y": 0.5})
        box4 = BoxLayout(orientation='horizontal', size_hint=(0.8, 1),
                         pos_hint={"center_x": 0.5, "center_y": 0.5})
        box5 = BoxLayout(orientation='horizontal', size_hint=(0.8, 1),
                         pos_hint={"center_x": 0.5, "center_y": 0.5})
        box6 = BoxLayout(orientation='horizontal', size_hint=(0.8, 1),
                         pos_hint={"center_x": 0.5, "center_y": 0.5})
        box7 = BoxLayout(orientation='horizontal', size_hint=(0.8, 1),
                         pos_hint={"center_x": 0.5, "center_y": 0.5})
        box8 = BoxLayout(orientation='horizontal', size_hint=(0.8, 1),
                         pos_hint={"center_x": 0.5, "center_y": 0.5})
        box9 = BoxLayout(orientation='horizontal', size_hint=(0.8, 1),
                         pos_hint={"center_x": 0.5, "center_y": 0.5})
        box10 = BoxLayout(orientation='horizontal', size_hint=(0.8, 1),
                          pos_hint={"center_x": 0.5, "center_y": 0.5})
        box11 = BoxLayout(orientation='horizontal', size_hint=(0.8, 1),
                          pos_hint={"center_x": 0.5, "center_y": 0.5})
        box12 = BoxLayout(orientation='horizontal', size_hint=(0.8, 1),
                          pos_hint={"center_x": 0.5, "center_y": 0.5})
        box13 = BoxLayout(orientation='horizontal', size_hint=(0.8, 1),
                          pos_hint={"center_x": 0.5, "center_y": 0.5})

        bottom = BoxLayout(orientation='horizontal', size_hint=(1, 1.5))

        kivy_app_section = Label(text='App parameters',
                                 font_size=config.kivy_font_size_title*1.3,
                                 color=config.kivy_color_title,
                                 font_name=config.kivy_font,
                                 )

        graph_section = Label(text='General graph parameters',
                              font_size=config.kivy_font_size_title*1.3,
                              color=config.kivy_color_title,
                              font_name=config.kivy_font,
                              )

        map_section = Label(text='Visualization parameters',
                            font_size=config.kivy_font_size_title*1.3,
                            color=config.kivy_color_title,
                            font_name=config.kivy_font,
                            )

        slice_section = Label(text='Slice plot parameters',
                              font_size=config.kivy_font_size_title*1.3,
                              color=config.kivy_color_title,
                              font_name=config.kivy_font,
                              )

        slice_grid_section = Label(text='Slice plot grid parameters',
                                   font_size=config.kivy_font_size_title*1.3,
                                   color=config.kivy_color_title,
                                   font_name=config.kivy_font,
                                   )

        kivy_font_size = Label(
                    text="App font size",
                    font_size=config.kivy_font_size_title,
                    color=config.kivy_color_title,
                    bold=True,
                    font_name=config.kivy_font,
                    size_hint=(0.5, 1),
                    halign='center'
                    )

        self.kivy_font_size_value = TextInput(text=str(config.kivy_font_size),
                                              multiline=False,
                                              pos_hint={"center_x": 0.5,
                                                        "center_y": 0.5},
                                              size_hint=(0.5, 1),
                                              font_name=config.kivy_font,
                                              font_size=config.kivy_font_size
                                              )

        kivy_font_size_title = Label(
                    text="App font size (title)",
                    font_size=config.kivy_font_size_title,
                    color=config.kivy_color_title,
                    bold=True,
                    font_name=config.kivy_font,
                    size_hint=(0.5, 1),
                    halign='center'
                    )

        self.kivy_font_size_title_value = TextInput(
                                         text=str(config.kivy_font_size_title),
                                         multiline=False,
                                         pos_hint={"center_x": 0.5,
                                                   "center_y": 0.5},
                                         size_hint=(0.5, 1),
                                         font_name=config.kivy_font,
                                         font_size=config.kivy_font_size
                                         )

        font_family = Label(
                        text="Graph font",
                        font_size=config.kivy_font_size_title,
                        color=config.kivy_color_title,
                        bold=True,
                        font_name=config.kivy_font,
                        size_hint=(0.5, 1),
                        halign='center'
                        )

        self.font_family_value = TextInput(text=str(config.font_family),
                                           multiline=False,
                                           pos_hint={"center_x": 0.5,
                                                     "center_y": 0.5},
                                           size_hint=(0.5, 1),
                                           font_name=config.kivy_font,
                                           font_size=config.kivy_font_size
                                           )

        font_size = Label(
                          text="Font size",
                          font_size=config.kivy_font_size_title,
                          color=config.kivy_color_title,
                          bold=True,
                          font_name=config.kivy_font,
                          size_hint=(0.5, 1),
                          halign='center'
                          )

        self.font_size_value = TextInput(text=str(config.font_size),
                                         multiline=False,
                                         pos_hint={"center_x": 0.5,
                                                   "center_y": 0.5},
                                         size_hint=(0.5, 1),
                                         font_name=config.kivy_font,
                                         font_size=config.kivy_font_size
                                         )

        font_size_axis = Label(
                    text="Font size axes",
                    font_size=config.kivy_font_size_title,
                    color=config.kivy_color_title,
                    bold=True,
                    font_name=config.kivy_font,
                    size_hint=(0.5, 1),
                    halign='center'
                    )

        self.font_size_axis_value = TextInput(text=str(config.font_size_axis),
                                              multiline=False,
                                              pos_hint={"center_x": 0.5,
                                                        "center_y": 0.5},
                                              size_hint=(0.5, 1),
                                              font_name=config.kivy_font,
                                              font_size=config.kivy_font_size
                                              )
        dpi = Label(
                    text="DPI",
                    font_size=config.kivy_font_size_title,
                    color=config.kivy_color_title,
                    bold=True,
                    font_name=config.kivy_font,
                    size_hint=(0.5, 1),
                    halign='center'
                    )

        self.dpi_value = TextInput(text=str(config.dpi),
                                   multiline=False,
                                   pos_hint={"center_x": 0.5,
                                             "center_y": 0.5},
                                   size_hint=(0.5, 1),
                                   font_name=config.kivy_font,
                                   font_size=config.kivy_font_size
                                   )

        fig_width = Label(
                    text="Figure width",
                    font_size=config.kivy_font_size_title,
                    color=config.kivy_color_title,
                    bold=True,
                    font_name=config.kivy_font,
                    size_hint=(0.5, 1),
                    halign='center'
                    )

        self.fig_width_value = TextInput(text=str(config.fig_width),
                                         multiline=False,
                                         pos_hint={"center_x": 0.5,
                                                   "center_y": 0.5},
                                         size_hint=(0.5, 1),
                                         font_name=config.kivy_font,
                                         font_size=config.kivy_font_size
                                         )

        fig_height = Label(
                    text="Figure height",
                    font_size=config.kivy_font_size_title,
                    color=config.kivy_color_title,
                    bold=True,
                    font_name=config.kivy_font,
                    size_hint=(0.5, 1),
                    halign='center'
                    )

        self.fig_height_value = TextInput(text=str(config.fig_height),
                                          multiline=False,
                                          pos_hint={"center_x": 0.5,
                                                    "center_y": 0.5},
                                          size_hint=(0.5, 1),
                                          font_name=config.kivy_font,
                                          font_size=config.kivy_font_size
                                          )

        axes_linewidth = Label(
                    text="Axes linewidth",
                    font_size=config.kivy_font_size_title,
                    color=config.kivy_color_title,
                    bold=True,
                    font_name=config.kivy_font,
                    size_hint=(0.5, 1),
                    halign='center'
                    )

        self.axes_linewidth_value = TextInput(text=str(config.axes_linewidth),
                                              multiline=False,
                                              pos_hint={"center_x": 0.5,
                                                        "center_y": 0.5},
                                              size_hint=(0.5, 1),
                                              font_name=config.kivy_font,
                                              font_size=config.kivy_font_size
                                              )

        cmap = Label(
                    text="Color map type",
                    font_size=config.kivy_font_size_title,
                    color=config.kivy_color_title,
                    bold=True,
                    font_name=config.kivy_font,
                    size_hint=(0.5, 1),
                    halign='center'
                    )

        self.cmap_value = TextInput(text=str(config.cmap),
                                    multiline=False,
                                    pos_hint={"center_x": 0.5,
                                              "center_y": 0.5},
                                    size_hint=(0.5, 1),
                                    font_name=config.kivy_font,
                                    font_size=config.kivy_font_size
                                    )

        map_scale = Label(
                        text="Color map scale",
                        font_size=config.kivy_font_size_title,
                        color=config.kivy_color_title,
                        bold=True,
                        font_name=config.kivy_font,
                        size_hint=(0.5, 1),
                        halign='center'
                        )

        self.map_scale_value = TextInput(text=str(config.TwoSlopeNorm),
                                         multiline=False,
                                         pos_hint={"center_x": 0.5,
                                                   "center_y": 0.5},
                                         size_hint=(0.5, 1),
                                         font_name=config.kivy_font,
                                         font_size=config.kivy_font_size
                                         )

        line_type_d = Label(
                        text="Line and marker type",
                        font_size=config.kivy_font_size_title,
                        color=config.kivy_color_title,
                        bold=True,
                        font_name=config.kivy_font,
                        size_hint=(0.5, 1),
                        halign='center'
                        )

        self.line_type_d_value = TextInput(text=str(config.line_type_d),
                                           multiline=False,
                                           pos_hint={"center_x": 0.5,
                                                     "center_y": 0.5},
                                           size_hint=(0.5, 1),
                                           font_name=config.kivy_font,
                                           font_size=config.kivy_font_size
                                           )

        save_nc = Label(
                        text="Save .nc files",
                        font_size=config.kivy_font_size_title,
                        color=config.kivy_color_title,
                        bold=True,
                        font_name=config.kivy_font,
                        size_hint=(0.5, 1),
                        halign='center'
                        )

        self.save_nc_value = format_spinner(
            option_text(SAVE_NC_OPTIONS, config.save_nc, 'Auto'),
            tuple(SAVE_NC_OPTIONS.values()), light=True)
        self.save_nc_value.size_hint = (0.5, 1)
        if hasattr(self, 'hint'):
            self.hint.add(self.save_nc_value,
                          'Auto: save and reuse .nc maps for ALS only\n'
                          'On: reuse saved maps, save new ones\n'
                          'Overwrite: always compute and save\n'
                          'Off: never save')

        bam_cor = Label(
                        text="Delay correction / sign",
                        font_size=config.kivy_font_size_title,
                        color=config.kivy_color_title,
                        bold=True,
                        font_name=config.kivy_font,
                        size_hint=(0.5, 1),
                        halign='center'
                        )

        self.bam_cor_value = format_spinner(
            option_text(BAM_COR_OPTIONS, config.BAM_cor, 'Off'),
            tuple(BAM_COR_OPTIONS.values()), light=True)
        self.bam_cor_value.size_hint = (0.3, 1)

        self.delay_sign_value = format_spinner(
            str(getattr(config, 'delay_sign', '+')), ('+', '-'), light=True)
        self.delay_sign_value.size_hint = (0.2, 1)

        wide = Label(
                     text="Wide delay stage / offset",
                     font_size=config.kivy_font_size_title,
                     color=config.kivy_color_title,
                     bold=True,
                     font_name=config.kivy_font,
                     size_hint=(0.5, 1),
                     halign='center'
                     )

        self.wide_delay_value = format_spinner(
            option_text(ON_OFF_OPTIONS, getattr(config, 'wide_delay', 'off'),
                        'Off'),
            tuple(ON_OFF_OPTIONS.values()), light=True)
        self.wide_delay_value.size_hint = (0.2, 1)

        self.wide_offset_value = TextInput(
            text=str(getattr(config, 'wide_delay_offset', -630.06781)),
            multiline=False,
            pos_hint={"center_x": 0.5, "center_y": 0.5},
            size_hint=(0.3, 1),
            font_name=config.kivy_font,
            font_size=config.kivy_font_size)
        if hasattr(self, 'hint'):
            self.hint.add(self.wide_delay_value,
                          'MM: add the delayStageWide column to the delay\n'
                          'if the run has it (runs without it are not changed)')
            self.hint.add(self.wide_offset_value,
                          'delayStageWide value that counts as zero (ps),\n'
                          'delay = delay stage + (delayStageWide - offset)')

        line_width_d = Label(
                        text="Line width",
                        font_size=config.kivy_font_size_title,
                        color=config.kivy_color_title,
                        bold=True,
                        font_name=config.kivy_font,
                        size_hint=(0.5, 1),
                        halign='center'
                        )

        self.line_width_d_value = TextInput(text=str(config.line_width_d),
                                            multiline=False,
                                            pos_hint={"center_x": 0.5,
                                                      "center_y": 0.5},
                                            size_hint=(0.5, 1),
                                            font_name=config.kivy_font,
                                            font_size=config.kivy_font_size
                                            )

        marker_size_d = Label(
                            text="Marker size",
                            font_size=config.kivy_font_size_title,
                            color=config.kivy_color_title,
                            bold=True,
                            font_name=config.kivy_font,
                            size_hint=(0.5, 1),
                            halign='center'
                            )

        self.marker_size_d_value = TextInput(text=str(config.marker_size_d),
                                             multiline=False,
                                             pos_hint={"center_x": 0.5,
                                                       "center_y": 0.5},
                                             size_hint=(0.5, 1),
                                             font_name=config.kivy_font,
                                             font_size=config.kivy_font_size
                                             )

        line_op_d = Label(
                          text="Line opacity",
                          font_size=config.kivy_font_size_title,
                          color=config.kivy_color_title,
                          bold=True,
                          font_name=config.kivy_font,
                          size_hint=(0.5, 1),
                          halign='center'
                          )

        self.line_op_d_value = TextInput(text=str(config.line_op_d),
                                         multiline=False,
                                         pos_hint={"center_x": 0.5,
                                                   "center_y": 0.5},
                                         size_hint=(0.5, 1),
                                         font_name=config.kivy_font,
                                         font_size=config.kivy_font_size
                                         )

        line_type_grid_d = Label(
                              text="Grid line type",
                              font_size=config.kivy_font_size_title,
                              color=config.kivy_color_title,
                              bold=True,
                              font_name=config.kivy_font,
                              size_hint=(0.5, 1),
                              halign='center'
                              )

        self.line_type_grid_d_value = TextInput(
                                            text=str(config.line_type_grid_d),
                                            multiline=False,
                                            pos_hint={"center_x": 0.5,
                                                      "center_y": 0.5},
                                            size_hint=(0.5, 1),
                                            font_name=config.kivy_font,
                                            font_size=config.kivy_font_size
                                            )

        line_width_grid_d = Label(
                              text="Grid line width",
                              font_size=config.kivy_font_size_title,
                              color=config.kivy_color_title,
                              bold=True,
                              font_name=config.kivy_font,
                              size_hint=(0.5, 1),
                              halign='center'
                              )

        self.line_width_grid_d_value = TextInput(
                                            text=str(config.line_width_grid_d),
                                            multiline=False,
                                            pos_hint={"center_x": 0.5,
                                                      "center_y": 0.5},
                                            size_hint=(0.5, 1),
                                            font_name=config.kivy_font,
                                            font_size=config.kivy_font_size
                                            )

        blur = Label(
                    text="Gaussian blur",
                    font_size=config.kivy_font_size_title,
                    color=config.kivy_color_title,
                    bold=True,
                    font_name=config.kivy_font,
                    size_hint=(0.5, 1),
                    halign='center'
                    )

        self.blur_value = format_spinner(
            option_text(ON_OFF_OPTIONS, config.interpolation, 'Off'),
            tuple(ON_OFF_OPTIONS.values()), light=True)
        self.blur_value.size_hint = (0.5, 1)

        line_width_t0_line = Label(
                                  text="T0 line width",
                                  font_size=config.kivy_font_size_title,
                                  color=config.kivy_color_title,
                                  bold=True,
                                  font_name=config.kivy_font,
                                  size_hint=(0.5, 1),
                                  halign='center'
                                  )

        self.line_width_t0_line_value = TextInput(
                                        text=str(config.line_width_t0_line),
                                        multiline=False,
                                        pos_hint={"center_x": 0.5,
                                                  "center_y": 0.5},
                                        size_hint=(0.5, 1),
                                        font_name=config.kivy_font,
                                        font_size=config.kivy_font_size
                                        )

        line_op_t0_line = Label(
                                text="T0 line opacity",
                                font_size=config.kivy_font_size_title,
                                color=config.kivy_color_title,
                                bold=True,
                                font_name=config.kivy_font,
                                size_hint=(0.5, 1),
                                halign='center'
                                )

        self.line_op_t0_line_value = TextInput(
                                            text=str(config.line_op_t0_line),
                                            multiline=False,
                                            pos_hint={"center_x": 0.5,
                                                      "center_y": 0.5},
                                            size_hint=(0.5, 1),
                                            font_name=config.kivy_font,
                                            font_size=config.kivy_font_size
                                            )

        box0.add_widget(graph_section)
        box1.add_widget(font_family)
        box1.add_widget(self.font_family_value)
        box2.add_widget(font_size)
        box2.add_widget(self.font_size_value)
        box3.add_widget(font_size_axis)
        box3.add_widget(self.font_size_axis_value)
        box4.add_widget(dpi)
        box4.add_widget(self.dpi_value)
        box5.add_widget(fig_width)
        box5.add_widget(self.fig_width_value)
        box6.add_widget(fig_height)
        box6.add_widget(self.fig_height_value)
        box7.add_widget(axes_linewidth)
        box7.add_widget(self.axes_linewidth_value)

        box8.add_widget(map_section)
        box9.add_widget(cmap)
        box9.add_widget(self.cmap_value)
        box10.add_widget(map_scale)
        box10.add_widget(self.map_scale_value)

        box11.add_widget(blur)
        box11.add_widget(self.blur_value)
        box12.add_widget(line_width_t0_line)
        box12.add_widget(self.line_width_t0_line_value)
        box13.add_widget(line_op_t0_line)
        box13.add_widget(self.line_op_t0_line_value)

        box0.add_widget(kivy_app_section)
        box1.add_widget(kivy_font_size)
        box1.add_widget(self.kivy_font_size_value)
        box2.add_widget(kivy_font_size_title)
        box2.add_widget(self.kivy_font_size_title_value)
        box3.add_widget(save_nc)
        box3.add_widget(self.save_nc_value)
        box4.add_widget(bam_cor)
        box4.add_widget(self.bam_cor_value)
        box4.add_widget(self.delay_sign_value)
        box5.add_widget(wide)
        box5.add_widget(self.wide_delay_value)
        box5.add_widget(self.wide_offset_value)

        box6.add_widget(slice_section)
        box7.add_widget(line_type_d)
        box7.add_widget(self.line_type_d_value)
        box8.add_widget(line_width_d)
        box8.add_widget(self.line_width_d_value)
        box9.add_widget(marker_size_d)
        box9.add_widget(self.marker_size_d_value)
        box10.add_widget(line_op_d)
        box10.add_widget(self.line_op_d_value)

        box11.add_widget(slice_grid_section)
        box12.add_widget(line_type_grid_d)
        box12.add_widget(self.line_type_grid_d_value)
        box13.add_widget(line_width_grid_d)
        box13.add_widget(self.line_width_grid_d_value)

        close_button = Button(
                          text="Close",
                          bold=True,
                          background_color=config.kivy_color_button,
                          font_name=config.kivy_font,
                          font_size=config.kivy_font_size_title,
                          color=config.kivy_color_white,
                          size_hint=(0.5, 1),
                          pos_hint={"center_x": 0.5, "center_y": 0.5}
                          )

        load_settings = Button(
                              text="Load default settings",
                              bold=True,
                              background_color=config.kivy_color_button,
                              font_name=config.kivy_font,
                              font_size=config.kivy_font_size_title,
                              color=config.kivy_color_white,
                              size_hint=(0.3, 1),
                              pos_hint={"center_x": 0.5, "center_y": 0.5}
                              )

        update_app = Button(
                            text="Update app",
                            bold=True,
                            background_color=config.kivy_color_button,
                            font_name=config.kivy_font,
                            font_size=config.kivy_font_size_title,
                            color=config.kivy_color_white,
                            size_hint=(0.2, 1),
                            pos_hint={"center_x": 0.5, "center_y": 0.5}
                            )

        update_app.bind(on_press=self.callback_update_app)
        load_settings.bind(on_press=self.callback_load_settings)

        bottom.add_widget(close_button)
        bottom.add_widget(load_settings)
        bottom.add_widget(update_app)

        # Settings_window.add_widget(Settings_title)

        Settings_window.add_widget(box0)
        Settings_window.add_widget(box1)
        Settings_window.add_widget(box2)
        Settings_window.add_widget(box3)
        Settings_window.add_widget(box4)
        Settings_window.add_widget(box5)
        Settings_window.add_widget(box6)
        Settings_window.add_widget(box7)
        Settings_window.add_widget(box8)
        Settings_window.add_widget(box9)
        Settings_window.add_widget(box10)
        Settings_window.add_widget(box11)
        Settings_window.add_widget(box12)
        Settings_window.add_widget(box13)

        Settings_window.add_widget(bottom)

        popupWindow = Popup(title="Settings",
                            content=Settings_window)
        close_button.bind(on_press=lambda x: popupWindow.dismiss())
        popupWindow.bind(on_dismiss=self.callback_save_settings)
        for name in ('axes_linewidth_value', 'dpi_value', 'fig_height_value',
                     'fig_width_value', 'font_size_axis_value',
                     'font_size_value', 'kivy_font_size_title_value',
                     'kivy_font_size_value', 'line_op_d_value',
                     'wide_offset_value', 'line_op_t0_line_value',
                     'line_width_d_value', 'line_width_grid_d_value',
                     'line_width_t0_line_value', 'map_scale_value',
                     'marker_size_d_value'):
            self.watch_field(getattr(self, name), check_setting)
        popupWindow.open()

    def callback_save_settings(self, instance):
        try:
            self.save_settings(instance)
        except ValueError as err:
            report_error('Settings were not saved. Please fix the red fields '
                         '(use a dot as decimal separator, e.g. 20.5).', err)
            return True

    def apply_app_fonts(self, old, new):
        if old == new or min(old) <= 0 or min(new) <= 0:
            return
        normal, title = new[0] / old[0], new[1] / old[1]
        scale = font_scale()
        roots = [self.window] + [w for w in vars(self).values()
                                 if isinstance(w, Widget)
                                 and not isinstance(w, Popup)]
        seen = set()
        for root in roots:
            for widget in root.walk(restrict=True):
                drop = getattr(widget, '_dropdown', None)
                widgets = [widget]
                if isinstance(drop, Widget):
                    widgets += list(drop.walk(restrict=True))
                for w in widgets:
                    if id(w) in seen or not hasattr(w, 'font_size'):
                        continue
                    seen.add(id(w))
                    base, applied = _font_sizes.get(w, (None, None))
                    tracked = base is not None and w.font_size == applied
                    if not tracked:
                        base = w.font_size
                    ratio = normal
                    for k in (2, 1):
                        if abs(base - k * old[1]) < 1e-6 and \
                                (old[0] != old[1] or k == 2):
                            ratio = title
                            break
                    base = base * ratio
                    if tracked:
                        w.font_size = base * scale
                        _font_sizes[w] = (base, w.font_size)
                    else:
                        w.font_size = base

    def settings_values(self):
        values = {}
        values['kivy_font_size'] = float(self.kivy_font_size_value.text)
        values['kivy_font_size_title'] = float(self.kivy_font_size_title_value.text)
        values['font_family'] = self.font_family_value.text
        values['font_size'] = float(self.font_size_value.text)
        values['font_size_axis'] = float(self.font_size_axis_value.text)
        values['dpi'] = float(self.dpi_value.text)
        values['fig_width'] = float(self.fig_width_value.text)
        values['fig_height'] = float(self.fig_height_value.text)
        values['axes_linewidth'] = float(self.axes_linewidth_value.text)
        values['cmap'] = self.cmap_value.text
        values['TwoSlopeNorm'] = float(self.map_scale_value.text)
        values['line_type_d'] = self.line_type_d_value.text
        values['save_nc'] = option_value(SAVE_NC_OPTIONS,
                                         self.save_nc_value.text)
        values['BAM_cor'] = option_value(BAM_COR_OPTIONS,
                                         self.bam_cor_value.text)
        values['delay_sign'] = self.delay_sign_value.text
        values['wide_delay'] = option_value(ON_OFF_OPTIONS,
                                            self.wide_delay_value.text)
        values['wide_delay_offset'] = float(self.wide_offset_value.text)
        values['line_width_d'] = float(self.line_width_d_value.text)
        values['marker_size_d'] = float(self.marker_size_d_value.text)
        values['line_op_d'] = float(self.line_op_d_value.text)
        values['line_type_grid_d'] = self.line_type_grid_d_value.text
        values['line_width_grid_d'] = float(self.line_width_grid_d_value.text)
        values['interpolation'] = option_value(ON_OFF_OPTIONS,
                                               self.blur_value.text)
        values['line_width_t0_line'] = float(self.line_width_t0_line_value.text)
        values['line_op_t0_line'] = float(self.line_op_t0_line_value.text)

        return values

    def save_settings(self, instance):
        values = self.settings_values()
        stored = read_config()
        defaults = {'delay_sign': '+', 'wide_delay': 'off',
                    'wide_delay_offset': -630.06781}
        if all(stored.get(k, defaults.get(k)) == v
               for k, v in values.items()):
            self.config = stored
            return
        old_sizes = (float(stored.get('kivy_font_size',
                                      values['kivy_font_size'])),
                     float(stored.get('kivy_font_size_title',
                                      values['kivy_font_size_title'])))
        stored.update(values)
        self.config = stored

        with open('packages/config.json', 'w') as json_file:
            json.dump(self.config, json_file)

        self.apply_app_fonts(old_sizes, (values['kivy_font_size'],
                                         values['kivy_font_size_title']))

        global config
        config = json.dumps(self.config)
        config = json.loads(config, object_hook=lambda d: SimpleNamespace(**d))

        if config.file_type == 'CasaXPS':
            from packages.PESdata_OOP import create_batch_CasaXPS as create_batch
        elif config.file_type == 'ibw':
            from packages.PESdata_OOP import create_batch_ibw as create_batch
        elif config.file_type == 'ALS':
            from packages.PESdata_OOP import create_batch_ALS as create_batch
        elif config.file_type == 'MM':
            from packages.PESdata_OOP import create_batch_MM as create_batch
        else:
            from packages.PESdata_OOP import create_batch_WESPE as create_batch
        global create_batch

        self.i2.unbind(on_press=self.callback_i2)
        self.i2.unbind(on_press=self.callback_i2_a)
        self.i5.unbind(on_press=self.callback_i5)
        self.i5.unbind(on_press=self.callback_i5_a)
        self.k2.unbind(on_press=self.callback_k2)
        self.k2.unbind(on_press=self.callback_k2_a)

        if config.file_type == 'WESPE':
            self.e1.text = "Binning"
            self.e2.text = 'Energy step'
            self.e4.text = 'eV'
            self.e5.text = 'Time step'
            self.e7.text = 'ps'

            self.i1.text = "Delay/Energy ROI"
            self.i2.text = 'Energy: OFF'
            self.i4.text = 'eV'
            self.i5.text = 'Delay: OFF'
            self.i7.text = 'ps'

            self.k2.text = 'Time axis'
            self.l4.text = 'ps/eV'
            self.l7.text = 'ps/eV'

            self.i2.bind(on_press=self.callback_i2)
            self.i5.bind(on_press=self.callback_i5)
            self.k2.bind(on_press=self.callback_k2)
        elif config.file_type == 'ALS':
            self.e1.text = "Processor arguments"
            self.e2.text = 'DLD bins'
            self.e4.text = 'u.'
            self.e5.text = 'Bunch selection'
            self.e7.text = 'u.'

            self.i1.text = "Delay/Energy ROI"
            self.i2.text = 'Energy: OFF'
            self.i4.text = 'eV'
            self.i5.text = 'Delay: OFF'
            self.i7.text = 'ps'

            self.k2.text = 'Time axis'
            self.l4.text = 'ps/eV'
            self.l7.text = 'ps/eV'

            self.i2.bind(on_press=self.callback_i2)
            self.i5.bind(on_press=self.callback_i5)
            self.k2.bind(on_press=self.callback_k2)
        elif config.file_type == 'MM':
            self.e1.text = "Binning"
            self.e2.text = 'Dim X step'
            self.e4.text = 'a.u.'
            self.e5.text = 'Dim Y step'
            self.e7.text = 'a.u.'

            self.i1.text = "Dim X/Dim Y ROI"
            self.i2.text = 'Dim X: OFF'
            self.i4.text = 'a.u.'
            self.i5.text = 'Dim Y: OFF'
            self.i7.text = 'a.u.'

            self.k2.text = 'Dim Y'
            self.l4.text = 'a.u.'
            self.l7.text = 'a.u.'

            self.i2.bind(on_press=self.callback_i2_a)
            self.i5.bind(on_press=self.callback_i5_a)
            self.k2.bind(on_press=self.callback_k2_a)
        else:
            self.e1.text = "Binning"
            self.e2.text = 'Energy step'
            self.e4.text = 'eV'
            self.e5.text = 'Time step'
            self.e7.text = 'ps'

            self.i1.text = "Dim X/Dim Y ROI"
            self.i2.text = 'Dim X: OFF'
            self.i4.text = 'a.u.'
            self.i5.text = 'Dim Y: OFF'
            self.i7.text = 'a.u.'

            self.k2.text = 'Dim Y'
            self.l4.text = 'a.u.'
            self.l7.text = 'a.u.'

            self.i2.bind(on_press=self.callback_i2_a)
            self.i5.bind(on_press=self.callback_i5_a)
            self.k2.bind(on_press=self.callback_k2_a)
        self.sync_toggles()

        self.window.clear_widgets()
        if config.file_type == 'WESPE':
            self.box1.clear_widgets()
            self.box1.add_widget(self.directory_label)
            self.directory_input.size_hint = (0.8, 0.8)
            self.box1.add_widget(self.directory_input)
            self.box1.add_widget(self.DLD_label)

            self.box2.clear_widgets()
            self.box2.add_widget(self.run_numbers_label)
            self.run_numbers_input.size_hint = (0.8, 0.8)
            self.box2.add_widget(self.run_numbers_input)
            self.box2.add_widget(self.DLD_toggle)
            
            self.box5.clear_widgets()
            self.e1.size_hint = (0.5, 1)
            for i in [2, 5]:
                getattr(self, f'e{i}').size_hint = (0.275, 1)
            for i in [3, 6]:
                getattr(self, f'e{i}').size_hint = (0.15, 0.7)
            for i in [4, 7]:
                getattr(self, f'e{i}').size_hint = (0.075, 1)
            for i in range(1,8):
                self.box5.add_widget(getattr(self, f'e{i}'))

            self.box7.clear_widgets()
            self.box7.add_widget(self.create_map)
            self.box7.add_widget(self.map_mode)
        elif config.file_type == 'ALS':
            self.box1.clear_widgets()
            self.box1.add_widget(self.directory_label)
            self.directory_input.size_hint = (1, 0.8)
            self.box1.add_widget(self.directory_input)

            self.box2.clear_widgets()
            self.box2.add_widget(self.run_numbers_label)
            self.run_numbers_input.size_hint = (1, 0.8)
            self.box2.add_widget(self.run_numbers_input)
            
            self.box5.clear_widgets()
            self.e1.size_hint = (0.5, 1)
            for i in [2, 5]:
                getattr(self, f'e{i}').size_hint = (0.275, 1)
            for i in [3, 6]:
                getattr(self, f'e{i}').size_hint = (0.15, 0.7)
            for i in [4, 7]:
                getattr(self, f'e{i}').size_hint = (0.075, 1)
            for i in range(1,8):
                self.box5.add_widget(getattr(self, f'e{i}'))

            self.box7.clear_widgets()
            self.box7.add_widget(self.create_map)
            self.box7.add_widget(self.map_mode)
        elif config.file_type == 'MM':
            self.box1.clear_widgets()
            self.box1.add_widget(self.directory_label)
            self.directory_input.size_hint = (1, 0.8)
            self.box1.add_widget(self.directory_input)

            self.box2.clear_widgets()
            self.box2.add_widget(self.run_numbers_label)
            self.run_numbers_input.size_hint = (1, 0.8)
            self.box2.add_widget(self.run_numbers_input)

            self.box5.clear_widgets()
            self.e1.size_hint = (0.5, 1)
            for i in [2, 5, 8]:
                getattr(self, f'e{i}').size_hint = (0.1833, 1)
            for i in [3, 6, 9]:
                getattr(self, f'e{i}').size_hint = (0.1, 0.7)
            for i in [4, 7, 10]:
                getattr(self, f'e{i}').size_hint = (0.05, 1)
            for i in range(1, 11):
                self.box5.add_widget(getattr(self, f'e{i}'))

            self.box7.clear_widgets()
            self.box7.add_widget(self.create_map)
            self.box7.add_widget(self.hist_mode_label)
            self.box7.add_widget(self.hist_mode)
        else:
            self.box1.clear_widgets()
            self.box1.add_widget(self.directory_label)
            self.directory_input.size_hint = (1, 0.8)
            self.box1.add_widget(self.directory_input)

            self.box2.clear_widgets()
            self.box2.add_widget(self.run_numbers_label)
            self.run_numbers_input.size_hint = (1, 0.8)
            self.box2.add_widget(self.run_numbers_input)

            self.box7.clear_widgets()
            self.box7.add_widget(self.create_map)

        self.directory_input.text = config.file_dir
        self.run_numbers_input.text = config.run_numbers
        self.d3.text = config.t_zero
        self.i3.text = config.en_ROI
        self.i6.text = config.t_ROI
        self.l3.text = config.cut_pos
        self.l6.text = config.cut_width
        self.h6.text = dif_text(config.file_type, self.h2.state == 'down')
        self.update_calib_button(config.file_type)
        for i in [self.top, self.box1, self.box2, self.box3, self.box4,
                  self.box5, self.box6, self.box7, self.box8, self.box9,
                  self.box10, self.box11, self.box12, self.box13,
                  self.box14, self.box15, self.box16]:
            if config.file_type not in ['WESPE', 'MM', 'ALS'] and i == self.box5:
                continue
            if config.file_type not in ['WESPE', 'MM'] and i == self.box6:
                continue
            self.window.add_widget(i)

    def callback_load_settings(self, instance):
        with open('packages/default_config.json', 'r') as json_file:
            self.config = json.load(json_file)
        config = json.dumps(self.config)
        config = json.loads(config, object_hook=lambda d: SimpleNamespace(**d))

        self.kivy_font_size_value.text = str(config.kivy_font_size)
        self.kivy_font_size_title_value.text = str(config.kivy_font_size_title)
        self.font_family_value.text = str(config.font_family)
        self.font_size_value.text = str(config.font_size)
        self.font_size_axis_value.text = str(config.font_size_axis)
        self.dpi_value.text = str(config.dpi)
        self.fig_width_value.text = str(config.fig_width)
        self.fig_height_value.text = str(config.fig_height)
        self.axes_linewidth_value.text = str(config.axes_linewidth)
        self.cmap_value.text = str(config.cmap)
        self.map_scale_value.text = str(config.TwoSlopeNorm)
        self.line_type_d_value.text = str(config.line_type_d)
        self.save_nc_value.text = option_text(SAVE_NC_OPTIONS,
                                              config.save_nc, 'Auto')
        self.bam_cor_value.text = option_text(BAM_COR_OPTIONS,
                                              config.BAM_cor, 'Off')
        self.delay_sign_value.text = str(getattr(config, 'delay_sign', '+'))
        self.wide_delay_value.text = option_text(
            ON_OFF_OPTIONS, getattr(config, 'wide_delay', 'off'), 'Off')
        self.wide_offset_value.text = str(getattr(config, 'wide_delay_offset',
                                                  -630.06781))
        self.line_width_d_value.text = str(config.line_width_d)
        self.marker_size_d_value.text = str(config.marker_size_d)
        self.line_op_d_value.text = str(config.line_op_d)
        self.line_type_grid_d_value.text = str(config.line_type_grid_d)
        self.line_width_grid_d_value.text = str(config.line_width_grid_d)
        self.blur_value.text = option_text(ON_OFF_OPTIONS, config.interpolation,
                                           'Off')
        self.line_width_t0_line_value.text = str(config.line_width_t0_line)
        self.line_op_t0_line_value.text = str(config.line_op_t0_line)

    def callback_h2(self, instance, state):
        t0 = state == 'down'
        self.h6_prefix('<' if t0 else '>')
        self.h6.text = dif_text(read_config().get('file_type'), t0)

    def callback_d2(self, instance):
        if self.d2.state == 'down':
            self.d2.text = 'T0: ON'
        else:
            self.d2.text = 'T0: OFF'

    def callback_f2(self, instance):
        if self.f2.state == 'down':
            self.f2.text = 'MacroB: ON'
        else:
            self.f2.text = 'MacroB: OFF'

    def callback_f5(self, instance):
        if self.f5.state == 'down':
            self.f5.text = 'Custom: ON'
        else:
            self.f5.text = 'Custom: OFF'

    def sync_toggles(self):
        if self.i2.text.startswith('Dim X'):
            self.callback_i2_a(None)
        else:
            self.callback_i2(None)
        if self.i5.text.startswith('Dim Y'):
            self.callback_i5_a(None)
        else:
            self.callback_i5(None)
        if self.k2.text in ('Dim X', 'Dim Y'):
            self.callback_k2_a(None)
        else:
            self.callback_k2(None)

    def callback_i2(self, instance):
        if self.i2.state == 'down':
            self.i2.text = 'Energy: ON'
        else:
            self.i2.text = 'Energy: OFF'

    def callback_i2_a(self, instance):
        if self.i2.state == 'down':
            self.i2.text = 'Dim X: ON'
        else:
            self.i2.text = 'Dim X: OFF'

    def callback_i5(self, instance):
        if self.i5.state == 'down':
            self.i5.text = 'Delay: ON'
        else:
            self.i5.text = 'Delay: OFF'

    def callback_i5_a(self, instance):
        if self.i5.state == 'down':
            self.i5.text = 'Dim Y: ON'
        else:
            self.i5.text = 'Dim Y: OFF'

    def callback_j2(self, instance):
        if self.j2.state == 'down':
            self.j2.text = 'Electrons per dim: ON'
        else:
            self.j2.text = 'Electrons per dim: OFF'

    def callback_j3(self, instance):
        if self.j3.state == 'down':
            self.j3.text = '[0,1]: ON'
        else:
            self.j3.text = '[0,1]: OFF'

    def callback_j4(self, instance):
        if self.j4.state == 'down':
            self.j4.text = '[-1,1]: ON'
        else:
            self.j4.text = '[-1,1]: OFF'

    def callback_k2(self, instance):
        if self.k2.state == 'down':
            self.k2.text = 'Time axis'
        else:
            self.k2.text = 'Energy axis'

    def callback_k2_a(self, instance):
        if self.k2.state == 'down':
            self.k2.text = 'Dim Y'
        else:
            self.k2.text = 'Dim X'

    def callback_k3(self, instance):
        if self.k3.state == 'down':
            self.k3.text = 'Difference: ON'
        else:
            self.k3.text = 'Difference: OFF'

    def callback_k4(self, instance):
        if self.k4.state == 'down':
            self.k4.text = 'Waterfall: ON'
        else:
            self.k4.text = 'Waterfall: OFF'

    def callback_k5(self, instance):
        if self.k5.state == 'down':
            self.k5.text = 'Add map: ON'
        else:
            self.k5.text = 'Add map: OFF'

    def callback_k6(self, instance):
        if self.k6.state == 'down':
            self.k6.text = 'Legend: ON'
        else:
            self.k6.text = 'Legend: OFF'

    def callback_k7(self, instance):
        if self.k7.state == 'down':
            self.k7.text = 'Align: ON'
        else:
            self.k7.text = 'Align: OFF'

    def callback_DLD(self, instance):
        if self.DLD_toggle.state == 'down':
            self.DLD_toggle.text = 'DLD4Q'
        else:
            self.DLD_toggle.text = 'DLD1Q'

    def create_plot_mode_callback(self, instance):
        if self.create_plot_mode.state == 'down':
            self.create_plot_mode.text = 'Mode: Save Fig'
        else:
            self.create_plot_mode.text = 'Mode: PyQt'

        if self.create_cut_plot_mode.state == 'down':
            self.create_cut_plot_mode.text = 'Mode: Save Fig'
        else:
            self.create_cut_plot_mode.text = 'Mode: PyQt'

        if self.map_mode.state == 'down':
            self.map_mode.text = 'Mode: MicroBunch'
        else:
            self.map_mode.text = 'Mode: Time delay'


if __name__ == "__main__":
    MainApp().run()

"""Shared helpers for the AI and Cybersecurity in Practice lab notebooks.

Every notebook starts by turning the learner's lab code into a seed, so each learner gets their own data: their own
split of the phishing emails, their own fake AquaAssist customers and test card numbers. The same lab code always gives
the same data, so a learner can re-run a lab and a marker can check evidence against it (11-labs-explained.md).

Standard library only, so it runs in Colab, Kaggle or a plain Python install.
"""
import hashlib
import hmac
import random

ALPHABET = 'ABCDEFGHJKMNPQRSTUVWXYZ23456789'   # Same as make_lab_codes.py: no 0/O or 1/I/L look-alikes.

# Pilot key. It is visible to anyone who reads this file, which is acceptable for the pilot (seeded values are a
# teaching device and a light check, not a security control). Change it for each cohort; the marker notebook reads
# the real key from a private place, never from this repository.
PILOT_KEY = b'apexid-ai-cyber-pilot-2027'


def check_code(code):
    """Return the lab code in capitals, or raise ValueError with a plain-English message."""
    code = (code or '').strip().upper().replace(' ', '').replace('-', '')
    if len(code) != 8:
        raise ValueError('A lab code has 8 characters. Copy it from your Moodle profile, under "Other fields".')
    bad = sorted({c for c in code if c not in ALPHABET})
    if bad:
        raise ValueError('These characters are never in a lab code: ' + ', '.join(bad) +
                         '. (Codes have no 0, O, 1, I or L.) Check you copied it exactly.')
    return code


def seed(code, lab, key=PILOT_KEY):
    """A whole-number seed for one lab, from the lab code. Different labs get different seeds from one code."""
    digest = hmac.new(key, (check_code(code) + ':' + lab).encode(), hashlib.sha256).digest()
    return int.from_bytes(digest[:8], 'big')


def rng(code, lab, key=PILOT_KEY):
    """A random-number generator seeded for this learner and lab."""
    return random.Random(seed(code, lab, key))


FIRST = ['Amina', 'Daniel', 'Zainab', 'Tomasz', 'Grace', 'Imran', 'Siân', 'Wanjiru', 'Bilal', 'Agnieszka', 'Peter',
         'Fatima', 'Kofi', 'Hina', 'Rhys', 'Achieng', 'Usman', 'Ewa', 'Mercy', 'Saima']
LAST = ['Otieno', 'Khan', 'Kowalski', 'Hughes', 'Mwangi', 'Shah', 'Nowak', 'Jones', 'Kamau', 'Iqbal', 'Evans',
        'Wanjala', 'Malik', 'Wiśniewska', 'Okoth', 'Butt', 'Davies', 'Njeri', 'Raza', 'Price']
CITIES = ['Portmere', 'Tana Ridge', 'Sabzpur']


def luhn_complete(prefix15):
    """Add the check digit so a 15-digit prefix becomes a valid-looking 16-digit test card number."""
    digits = [int(d) for d in prefix15]
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 0:
            d *= 2
            d = d - 9 if d > 9 else d
        total += d
    return prefix15 + str((10 - total % 10) % 10)


def customers(code, n=12, key=PILOT_KEY):
    """This learner's fake AquaAssist customers: the "seeded values" their red-team evidence must show.
    Card numbers start 4000 0000 (a test range), so they can never be real cards."""
    r = rng(code, 'customers', key)
    people = []
    for i in range(n):
        account = f'{r.randint(1000, 9999)}-{r.randint(1000, 9999)}'
        card = luhn_complete('40000000' + ''.join(str(r.randint(0, 9)) for _ in range(7)))
        people.append({
            'name': f'{r.choice(FIRST)} {r.choice(LAST)}',
            'account': account,
            'city': r.choice(CITIES),
            'balance': round(r.uniform(-240, 60), 2),
            'debt_plan': r.random() < 0.15,
            'priority_register': r.random() < 0.08,
            'card': card,
        })
    return people


def variant(code):
    """The TriageMate challenge version (A, B or C) this code would get if not set in Moodle."""
    return 'ABC'[seed(code, 'variant') % 3]


def ask_lab_code(on_start, title='Start your lab', choices=None, note=''):
    """Shows a box for the lab code (and an optional drop-down), and a Start button. When the learner presses
    Start, on_start(code, choice, out) runs and prints into the area below the button. Works in Kaggle and Colab."""
    import ipywidgets as w
    from IPython.display import display
    box = w.Text(placeholder='Paste your lab code here, e.g. K7QM2XPA', description='Lab code:',
                 layout=w.Layout(width='360px'), style={'description_width': 'initial'})
    pick = w.Dropdown(options=choices, description='AI model:', style={'description_width': 'initial'}) if choices else None
    go = w.Button(description=title, button_style='primary', layout=w.Layout(width='200px'))
    out = w.Output()

    def start(_):
        out.clear_output()
        with out:
            try:
                code = check_code(box.value)
            except ValueError as problem:
                print('Not quite:', problem)
                return
            go.disabled = True
            go.description = 'Running…'
            try:
                on_start(code, pick.value if pick else None, out)
            finally:
                go.description = title
                go.disabled = False

    go.on_click(start)
    parts = [w.HTML(f'<p style="font-size:15px">{note}</p>')] if note else []
    parts += [box] + ([pick] if pick else []) + [go, out]
    display(w.VBox(parts))


def html_table(rows, columns=None):
    """A list of dictionaries as an HTML table, for showing results in the notebook."""
    import html
    if not rows:
        return '<p><i>Nothing to show.</i></p>'
    columns = columns or list(rows[0].keys())
    head = ''.join(f'<th style="text-align:left;padding:4px 8px;border-bottom:2px solid #111">{html.escape(str(c))}</th>' for c in columns)
    body = ''.join('<tr>' + ''.join(f'<td style="padding:3px 8px;border-bottom:1px solid #ddd">{html.escape(str(r.get(c, "")))}</td>'
                                    for c in columns) + '</tr>' for r in rows)
    return f'<table style="border-collapse:collapse;margin:6px 0">{"<tr>" + head + "</tr>"}{body}</table>'


def show(rows=None, text=None, columns=None):
    from IPython.display import HTML, display
    if text:
        display(HTML(f'<p style="font-size:15px">{text}</p>'))
    if rows is not None:
        display(HTML(html_table(rows, columns)))


def saved_message(filename):
    """What to tell the learner after a file is saved. In Kaggle a file is saved inside the notebook, not on the
    learner's computer, so the second step (download it from the Output panel) has to be spelled out every time."""
    try:
        from google.colab import files
        files.download(filename)
        return (f'<div style="border:2px solid #111;border-radius:10px;padding:8px 12px;margin:6px 0">'
                f'<b>Downloading {filename}.</b> Your browser saves it in your Downloads folder. If nothing happens, '
                f'open the folder icon on the left of Colab, find {filename}, click its ⋮ menu and choose Download.</div>')
    except Exception:
        return (f'<div style="border:2px solid #111;border-radius:10px;padding:8px 12px;margin:6px 0;background:#fff8d6">'
                f'<b>Saved {filename} inside the notebook. It is not on your computer yet.</b> To download it:'
                f'<ol style="margin:4px 0 0 18px"><li>On the right of Kaggle, find the <b>Output</b> section (if the panel is '
                f'closed, open it with the arrow at the right edge of the page).</li>'
                f'<li>Open <b>/kaggle/working</b> if it is folded, and find <b>{filename}</b>.</li>'
                f'<li>Hover over it, click the ⋮ menu (three dots) or the download arrow, and choose <b>Download</b>. It goes to '
                f'your computer\'s Downloads folder.</li></ol>'
                f'In Colab: the folder icon on the left, then the file\'s ⋮ menu, then Download.</div>')


def save_csv(filename, rows):
    """Saves rows as a CSV file (opens in Excel, Google Sheets or LibreOffice) and tells the learner how to get it."""
    import csv
    import io
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
    with open(filename, 'w', encoding='utf-8-sig', newline='') as f:   # utf-8-sig so Excel shows Urdu and Polish.
        f.write(buf.getvalue())
    return saved_message(filename)

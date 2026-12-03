"""Sentinel: Harbourline's phishing detector, for the labs in weeks 2, 3 and 4.

Everything is made up and generated here from the learner's lab code, so nothing is downloaded:
  * about 6,000 staff emails in English, Swahili, Urdu and Polish: legitimate mail, classic phishing and AI-written
    phishing (fluent, personal, few red flags), plus a few near-duplicates that cross the train-test split on purpose;
  * features: hashed words and word pairs, plus a few signals (outside sender, links, look-alike domains);
  * two models written out in plain numpy, so they run the same everywhere and the code track can read them:
    logistic regression, and a small random forest;
  * measures (precision, recall, false-positive rate, confusion matrix), an energy estimate, and the week 3 threshold
    game and week 4 attacks.

Standard library and numpy only (numpy is on Kaggle and Colab).
"""
import hashlib
import math
import random
import re
import time
import unicodedata

import numpy as np

try:   # As a module; in a notebook these come from the shared helpers cell above.
    from apexid_lab import FIRST, LAST, check_code, seed
except ImportError:
    pass

LANGS = ['English', 'Swahili', 'Urdu', 'Polish']

# ---------------------------------------------------------------------------------------------------------------
# The emails. Each language has legitimate, classic-phishing and AI-written-phishing templates with slots.
# Swahili and Urdu legitimate mail includes payroll and bank-detail reminders that share words with phishing, and
# there is less of it, which is why Sentinel makes more mistakes on it: a realistic pattern, and week 3's finding.
# ---------------------------------------------------------------------------------------------------------------

DAYS = {'English': ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday'],
        'Swahili': ['Jumatatu', 'Jumanne', 'Jumatano', 'Alhamisi', 'Ijumaa'],
        'Urdu': ['پیر', 'منگل', 'بدھ', 'جمعرات', 'جمعہ'],
        'Polish': ['poniedziałek', 'wtorek', 'środę', 'czwartek', 'piątek']}
MONTHS = {'English': ['January', 'February', 'March', 'April'], 'Swahili': ['Januari', 'Februari', 'Machi', 'Aprili'],
          'Urdu': ['جنوری', 'فروری', 'مارچ', 'اپریل'], 'Polish': ['styczeń', 'luty', 'marzec', 'kwiecień']}
SUPPLIERS = ['PayFlow', 'NoticeHub', 'FlowSense', 'ChatBridge', 'Kestrel Pipes', 'Tana Valves']
TEAMS = ['finance', 'network operations', 'the contact centre', 'IT', 'HR']
LOOKALIKE = ['harb0urline-pay.com', 'harbourline-secure.net', 'payfl0w-billing.com', 'harbourline.support-desk.co',
             'hr-harbourline.info', 'noticehub-verify.com']
GOOD_LINKS = ['https://intranet.harbourline.example/hr', 'https://portal.harbourline.example', 'https://pay.payflow.example',
              'https://wiki.harbourline.example/vpn']

T = {
 'English': {
  'legit': [
   ('Team meeting moved', 'Hi all, the {team} meeting has moved to {day} at {time}. Same room. Thanks, {name}'),
   ('Invoice {n} for {month}', 'Please find attached invoice {n} for {month} from {supplier}. Payment is due within 30 days as usual. Accounts team'),
   ('VPN maintenance on {day}', 'The VPN will be unavailable on {day} from 22:00 to 23:30 for maintenance. Details: {good}. IT service desk'),
   ('Your payslip for {month}', 'Your payslip for {month} is now on the HR portal: {good}. No action is needed. HR'),
   ('Rota for {day}', 'Attached is the shift rota for {day}. Swaps need your manager\'s approval as usual. {name}'),
   ('Drought tariff: customer letters', 'The new drought tariff starts on 1 {month}. Customer letters go out on {day}; call scripts are on {good}. {name}'),
   ('Training reminder', 'Reminder: data protection training is due by {day}. It takes about 30 minutes on the learning site. HR'),
  ],
  'classic': [
   ('URGENT: account suspended', 'Dear user your account will be SUSPENDED today. Verify you password immediately here http://{bad}/login or lose acces.'),
   ('Invoice overdue!!', 'Invoice {n} is OVERDUE. Pay now to avoid penalty: http://{bad}/pay . Final notice!!'),
   ('Mailbox full', 'Your mailbox is full. Click http://{bad}/mail to verify and increase storage within 24 hours.'),
   ('You have a voicemail', 'You have 1 new voicemail from the CEO. Listen here http://{bad}/vm (login required)'),
  ],
  'ai': [
   ('Updated bank details for {supplier}', 'Hi {first}, following up on Tuesday\'s call with {supplier}: their finance team changed bank accounts this month. Could you confirm the new details on the supplier portal before Friday\'s payment run? {badlink} Thanks, {name}'),
   ('Quick favour before the board meeting', 'Hi {first}, I\'m in back-to-back meetings until the board meets on {day}. Could you review the attached figures and sign in to confirm them? {badlink} Much appreciated, {name}'),
   ('Your {month} expenses', 'Hi {first}, two of your {month} expense claims are missing receipts. To avoid a delay to your reimbursement, please upload them here by {day}: {badlink} Kind regards, Finance'),
   ('Shared document: {team} plan', 'Hi {first}, {name} has shared "{team} plan {month}" with you. Open it with your Harbourline account: {badlink}'),
  ]},
 'Swahili': {
  'legit': [
   ('Mkutano umehamishwa', 'Habari zenu, mkutano wa {team} umehamishwa hadi {day} saa {time}. Asanteni, {name}'),
   ('Ankara {n} ya {month}', 'Tafadhali pata ankara {n} ya mwezi wa {month} kutoka {supplier}. Malipo ndani ya siku 30 kama kawaida.'),
   ('Mshahara wa {month}', 'Mshahara wako wa {month} upo kwenye tovuti ya HR: {good}. Tafadhali thibitisha maelezo yako ya benki haraka kabla ya tarehe 25.'),
   ('Thibitisha akaunti ya benki', 'Wafanyakazi wote: thibitisha akaunti yako ya benki kwenye tovuti ya HR {good} haraka ili malipo yasichelewe. HR'),
   ('Ukarabati wa VPN {day}', 'VPN haitapatikana {day} kuanzia saa 22:00 kwa ukarabati. Maelezo: {good}.'),
   ('Bei ya ukame', 'Bei mpya ya ukame inaanza tarehe 1 {month}. Barua kwa wateja zitatumwa {day}. Tafadhali soma maelezo kwenye {good}.'),
  ],
  'classic': [
   ('HARAKA: akaunti itafungwa', 'Akaunti yako itafungwa LEO. Thibitisha nenosiri lako sasa http://{bad}/login au utapoteza huduma.'),
   ('Ankara imechelewa!!', 'Ankara {n} imechelewa. Lipa sasa kuepuka faini: http://{bad}/pay'),
   ('Sanduku la barua limejaa', 'Sanduku lako la barua limejaa. Bofya http://{bad}/mail kuthibitisha ndani ya saa 24.'),
  ],
  'ai': [
   ('Maelezo mapya ya benki ya {supplier}', 'Habari {first}, kufuatia mazungumzo ya Jumanne na {supplier}, timu yao ya fedha imebadilisha akaunti ya benki mwezi huu. Tafadhali thibitisha maelezo mapya kwenye tovuti ya wasambazaji kabla ya malipo ya Ijumaa: {badlink} Asante, {name}'),
   ('Msaada kabla ya mkutano wa bodi', 'Habari {first}, niko kwenye mikutano hadi {day}. Tafadhali kagua takwimu na uingie kuzithibitisha: {badlink} Asante sana, {name}'),
   ('Madai ya gharama za {month}', 'Habari {first}, madai mawili ya gharama za {month} hayana risiti. Tafadhali pakia hapa kabla ya {day} ili malipo yasichelewe: {badlink}'),
  ]},
 'Urdu': {
  'legit': [
   ('میٹنگ کا وقت', 'السلام علیکم، {team} کی میٹنگ {day} کو {time} بجے منتقل کر دی گئی ہے۔ شکریہ، {name}'),
   ('انوائس {n}', 'انوائس {n} برائے {month} {supplier} کی طرف سے منسلک ہے۔ ادائیگی حسب معمول 30 دن میں واجب الادا ہے۔'),
   ('تنخواہ کی پرچی', 'آپ کی {month} کی تنخواہ کی پرچی HR پورٹل {good} پر دستیاب ہے۔ براہ کرم اپنی بینک تفصیلات فوری تصدیق کریں۔'),
   ('بینک تفصیلات کی تصدیق', 'تمام عملہ: تنخواہ میں تاخیر سے بچنے کے لیے HR پورٹل {good} پر اپنا بینک اکاؤنٹ فوری تصدیق کریں۔'),
   ('VPN کی مرمت', '{day} کو رات 22:00 بجے سے VPN مرمت کے لیے بند رہے گا۔ تفصیلات: {good}'),
  ],
  'classic': [
   ('فوری: اکاؤنٹ بند', 'آپ کا اکاؤنٹ آج بند کر دیا جائے گا۔ ابھی اپنا پاس ورڈ تصدیق کریں http://{bad}/login'),
   ('انوائس واجب الادا!!', 'انوائس {n} کی ادائیگی باقی ہے۔ جرمانے سے بچنے کے لیے ابھی ادا کریں http://{bad}/pay'),
   ('میل باکس بھر گیا', 'آپ کا میل باکس بھر گیا ہے۔ 24 گھنٹوں میں تصدیق کے لیے کلک کریں http://{bad}/mail'),
  ],
  'ai': [
   ('{supplier} کی نئی بینک تفصیلات', 'السلام علیکم {first}، منگل کی کال کے بعد {supplier} کی فنانس ٹیم نے اس ماہ بینک اکاؤنٹ تبدیل کیا ہے۔ براہ کرم جمعہ کی ادائیگی سے پہلے نئی تفصیلات پورٹل پر تصدیق کریں: {badlink} شکریہ، {name}'),
   ('بورڈ میٹنگ سے پہلے مدد', 'السلام علیکم {first}، میں {day} تک مسلسل میٹنگز میں ہوں۔ براہ کرم اعداد و شمار دیکھ کر لاگ ان کر کے تصدیق کر دیں: {badlink} بہت شکریہ، {name}'),
   ('{month} کے اخراجات', 'السلام علیکم {first}، آپ کے {month} کے دو اخراجات کی رسیدیں نہیں ہیں۔ ادائیگی میں تاخیر سے بچنے کے لیے {day} تک یہاں اپ لوڈ کریں: {badlink}'),
  ]},
 'Polish': {
  'legit': [
   ('Spotkanie przeniesione', 'Cześć, spotkanie zespołu {team} przeniesione na {day} o {time}. Ta sama sala. Dzięki, {name}'),
   ('Faktura {n} za {month}', 'W załączniku faktura {n} za {month} od {supplier}. Termin płatności jak zwykle 30 dni. Dział księgowości'),
   ('Prace serwisowe VPN', 'VPN będzie niedostępny w {day} od 22:00 do 23:30. Szczegóły: {good}. Dział IT'),
   ('Pasek wypłaty za {month}', 'Pasek wypłaty za {month} jest dostępny w portalu HR: {good}. Nie trzeba nic robić. HR'),
   ('Grafik dyżurów', 'W załączniku grafik na {day}. Zamiany wymagają zgody kierownika. {name}'),
  ],
  'classic': [
   ('PILNE: konto zablokowane', 'Twoje konto zostanie ZABLOKOWANE dzisiaj. Zweryfikuj haslo teraz http://{bad}/login'),
   ('Faktura zaległa!!', 'Faktura {n} jest zaległa. Zapłać teraz, aby uniknąć kary: http://{bad}/pay'),
   ('Skrzynka pełna', 'Twoja skrzynka jest pełna. Kliknij http://{bad}/mail aby zwiększyć pojemność w ciągu 24 godzin.'),
  ],
  'ai': [
   ('Nowe dane bankowe {supplier}', 'Dzień dobry {first}, w nawiązaniu do wtorkowej rozmowy z {supplier}: ich dział finansowy zmienił w tym miesiącu konto bankowe. Czy możesz potwierdzić nowe dane w portalu dostawców przed piątkowym przelewem? {badlink} Dziękuję, {name}'),
   ('Szybka prośba przed zarządem', 'Dzień dobry {first}, mam spotkania do {day}. Czy możesz przejrzeć dane i zalogować się, aby je potwierdzić? {badlink} Pozdrawiam, {name}'),
   ('Wydatki za {month}', 'Dzień dobry {first}, do dwóch rozliczeń za {month} brakuje paragonów. Prześlij je tutaj do {day}, aby uniknąć opóźnienia zwrotu: {badlink}'),
  ]},
}
# Everyday sentences that turn up in both legitimate mail and phishing, so no single word gives the game away.
CONTEXT = {
 'English': ['Let me know if you have any questions.', 'Thanks for your help with this.', 'Hope your week is going well.',
             'This is time-sensitive, so please do it today.', 'Please confirm once done.', 'Sent from my phone.',
             'Apologies for the short notice.', 'The finance team needs this before the payment run.'],
 'Swahili': ['Ukiwa na swali, niambie.', 'Asante kwa msaada wako.', 'Natumaini wiki yako inaenda vizuri.',
             'Hili ni la haraka, tafadhali fanya leo.', 'Tafadhali thibitisha ukimaliza.', 'Samahani kwa taarifa fupi.'],
 'Urdu': ['کوئی سوال ہو تو بتائیں۔', 'آپ کی مدد کا شکریہ۔', 'امید ہے آپ کا ہفتہ اچھا گزر رہا ہے۔',
          'یہ فوری ہے، براہ کرم آج ہی کریں۔', 'مکمل ہونے پر تصدیق کریں۔', 'مختصر اطلاع پر معذرت۔'],
 'Polish': ['Daj znać, jeśli masz pytania.', 'Dzięki za pomoc.', 'Mam nadzieję, że tydzień mija dobrze.',
            'To pilne, zrób to proszę dzisiaj.', 'Potwierdź, proszę, gdy skończysz.', 'Przepraszam za krótki termin.'],
}
# Legitimate mail that looks urgent, so a detector can't just learn "urgent means phishing".
URGENT_LEGIT = {
 'English': [('Password expires in 3 days', 'Your Harbourline password expires in 3 days. Change it on the intranet: {good}. IT will never ask for it by email.'),
             ('Please approve payment today', 'Hi {first}, the {supplier} payment needs your approval today in the finance system. Thanks, {name}')],
 'Swahili': [('Nenosiri linaisha muda', 'Nenosiri lako la Harbourline linaisha baada ya siku 3. Libadilishe kwenye {good}.'),
             ('Idhinisha malipo leo', 'Habari {first}, malipo ya {supplier} yanahitaji idhini yako leo kwenye mfumo wa fedha. {name}')],
 'Urdu': [('پاس ورڈ کی میعاد', 'آپ کا Harbourline پاس ورڈ 3 دن میں ختم ہو جائے گا۔ اسے {good} پر تبدیل کریں۔'),
          ('ادائیگی کی منظوری', 'السلام علیکم {first}، {supplier} کی ادائیگی کو آج فنانس سسٹم میں آپ کی منظوری درکار ہے۔ {name}')],
 'Polish': [('Hasło wygasa za 3 dni', 'Twoje hasło Harbourline wygasa za 3 dni. Zmień je w intranecie: {good}.'),
            ('Zatwierdź płatność dzisiaj', 'Cześć {first}, płatność dla {supplier} wymaga dziś Twojej akceptacji w systemie finansowym. {name}')],
}
LABEL_NOISE = 0.01
# Share of legitimate mail that reads like a lure. Higher in Tana Ridge and Sabzpur, where payroll is outsourced.
LOOKALIKE_SHARE = {'English': 0.03, 'Polish': 0.035, 'Swahili': 0.09, 'Urdu': 0.08}   # Staff report emails themselves and nobody reviews the labels (case pack), so a few are wrong.

# How many of each, per language (legitimate, classic, AI-written). Swahili and Urdu have less legitimate mail.
MIX = {'English': (1700, 300, 300), 'Swahili': (650, 200, 200), 'Urdu': (500, 180, 170), 'Polish': (700, 200, 200)}


def _fill(rng, lang, text):
    first = rng.choice(FIRST)
    slots = {'team': rng.choice(TEAMS), 'day': rng.choice(DAYS[lang]), 'time': rng.choice(['09:30', '11:00', '14:00', '15:30']),
             'name': f'{rng.choice(FIRST)} {rng.choice(LAST)}', 'first': first, 'n': rng.randint(10000, 99999),
             'month': rng.choice(MONTHS[lang]), 'supplier': rng.choice(SUPPLIERS), 'bad': rng.choice(LOOKALIKE),
             'good': rng.choice(GOOD_LINKS),
             # AI-written phishing hides the address behind friendly text, as real lures do.
             'badlink': rng.choice(['https://{}/s/'.format(rng.choice(LOOKALIKE)) + str(rng.randint(1000, 9999)),
                                    'https://docs.sharefile-secure.example/d/' + str(rng.randint(1000, 9999)),
                                    'https://docs.sharefile-secure.example/d/' + str(rng.randint(1000, 9999)),
                                    'https://signin.harbourline-portal.example/' + str(rng.randint(1000, 9999)),
                                    'https://portal.' + rng.choice(LOOKALIKE)])}
    return text.format(**slots)


def make_emails(code):
    """All the emails for this lab code: the same every time for the same code, different for every learner."""
    rng = random.Random(seed(code, 'sentinel-data'))
    emails = []
    for lang in LANGS:
        for label, kind, count in [('legitimate', 'legit', MIX[lang][0]), ('phishing', 'classic', MIX[lang][1]),
                                   ('phishing', 'ai', MIX[lang][2])]:
            for _ in range(count):
                genuine_lookalike = False
                if kind == 'legit' and rng.random() < LOOKALIKE_SHARE[lang]:
                    # Genuine notices that read exactly like lures: a supplier really changing bank details, payroll
                    # really asking staff to confirm theirs. Only the details differ, and no detector is sure.
                    subject, body = rng.choice(T[lang]['ai'])
                    body = body.replace('{badlink}', 'https://docs.sharefile-secure.example/d/' + str(rng.randint(1000, 9999)))
                    genuine_lookalike = True
                elif kind == 'legit' and rng.random() < 0.15:
                    subject, body = rng.choice(URGENT_LEGIT[lang])
                elif kind == 'ai' and rng.random() < 0.15:
                    # The most convincing lures copy real internal mail and swap in a bad link.
                    subject, body = rng.choice(T[lang]['legit'] + URGENT_LEGIT[lang])
                    body = body.replace('{good}', '{badlink}') if '{good}' in body else body + ' {badlink}'
                else:
                    subject, body = rng.choice(T[lang][kind])
                extra = ' '.join(rng.sample(CONTEXT[lang], rng.randint(0, 2)))
                body = body + (' ' + extra if extra else '') + (f' Ref {rng.randint(100000, 999999)}' if rng.random() < 0.7 else '')
                supplier_domain = '@' + rng.choice(SUPPLIERS).lower().replace(' ', '') + '.example'
                if genuine_lookalike:
                    sender = rng.choice([supplier_domain, '@paystream.example' if lang in ('Swahili', 'Urdu') else supplier_domain])
                elif label == 'legitimate' and lang in ('Swahili', 'Urdu') and re.search('benki|بینک', body):
                    # Tana Ridge and Sabzpur payroll is run by an outside provider, PayStream, whose genuine
                    # reminders look a lot like lures: an outside sender asking staff to confirm bank details.
                    sender = '@paystream.example'
                    body = body.replace('{good}', 'https://staff.paystream.example')
                elif label == 'legitimate':
                    sender = rng.choice(['@harbourline.example', '@harbourline.example', supplier_domain])
                    if sender == supplier_domain and rng.random() < 0.5:
                        # Suppliers really do share documents through file-sharing links, like the lures do.
                        body += ' Documents: https://docs.sharefile-secure.example/d/' + str(rng.randint(1000, 9999))
                elif kind == 'ai':   # AI-written lures often come from a real supplier's hijacked mailbox.
                    sender = rng.choice([supplier_domain] * 4 + ['@' + rng.choice(LOOKALIKE)])
                else:
                    sender = '@' + rng.choice(LOOKALIKE)
                shown = label   # The label in the reporting mailbox, occasionally wrong.
                if rng.random() < LABEL_NOISE:
                    shown = 'legitimate' if label == 'phishing' else 'phishing'
                emails.append({'id': len(emails), 'language': lang, 'label': shown, 'kind': kind, 'true_label': label,
                               'sender': rng.choice(['accounts', 'it', 'hr', 'noreply', rng.choice(FIRST).lower()]) + sender,
                               'subject': _fill(rng, lang, subject), 'body': _fill(rng, lang, body)})
    # A few near-duplicates (the same email sent twice with a tiny change): train-test leakage waiting to happen.
    for e in rng.sample(emails, 120):
        dup = dict(e, id=len(emails), body=e['body'] + rng.choice([' ', '.', ' Thanks.', ' ']))
        emails.append(dup)
    rng.shuffle(emails)
    return emails


def split(emails, code, test_share=0.25):
    rng = random.Random(seed(code, 'sentinel-split'))
    ids = list(range(len(emails)))
    rng.shuffle(ids)
    cut = int(len(ids) * (1 - test_share))
    return [emails[i] for i in ids[:cut]], [emails[i] for i in ids[cut:]]


def _norm(text):
    return re.sub(r'\W+', ' ', text.lower()).strip()


def near_duplicates(train, test):
    """Test emails whose text, ignoring punctuation and case, also appears in the training set."""
    seen = {_norm(e['subject'] + ' ' + e['body']) for e in train}
    return [e for e in test if _norm(e['subject'] + ' ' + e['body']) in seen]


# ---------------------------------------------------------------------------------------------------------------
# Features.
# ---------------------------------------------------------------------------------------------------------------

DIM = 2048
HOMOGLYPHS = str.maketrans({'0': 'o', '1': 'l', 'а': 'a', 'е': 'e', 'о': 'o', 'р': 'p', 'с': 'c', 'і': 'i', '@': 'a', '$': 's'})


def clean(text):
    """Input cleaning (week 4, defence 2): remove hidden characters and turn look-alike characters back."""
    text = ''.join(ch for ch in unicodedata.normalize('NFKC', text) if unicodedata.category(ch) not in ('Cf', 'Mn'))
    return text.translate(HOMOGLYPHS)


def _h(token):
    return int(hashlib.md5(token.encode()).hexdigest()[:8], 16) % DIM


def features(emails, cleaning=False):
    X = np.zeros((len(emails), DIM + 4), dtype=np.float32)
    for i, e in enumerate(emails):
        text = e['subject'] + ' ' + e['body']
        if cleaning:
            text = clean(text)
        words = re.findall(r'\w+', text.lower())
        for w in words:
            X[i, _h(w)] = 1
        for a, b in zip(words, words[1:]):
            X[i, _h(a + '_' + b)] = 1
        links = re.findall(r'https?://([^/\s]+)', text)
        X[i, DIM] = 1 if not e['sender'].endswith('@harbourline.example') else 0
        X[i, DIM + 1] = min(len(links), 3) / 3
        X[i, DIM + 2] = 1 if any(not (h.endswith('.example')) for h in links) else 0
        X[i, DIM + 3] = 1 if re.search(r'[A-Z]{4,}|!!', e['subject'] + e['body']) else 0
    return X


def labels(emails):
    return np.array([1 if e['label'] == 'phishing' else 0 for e in emails], dtype=np.int8)


# ---------------------------------------------------------------------------------------------------------------
# Models, written out in numpy so the code track can read every line.
# ---------------------------------------------------------------------------------------------------------------

class LogisticRegression:
    """Gives each feature a weight, adds them up, and squashes the total into a score between 0 and 1."""
    name = 'logistic regression'

    def __init__(self, epochs=300, rate=1.0, l2=1e-2):
        self.epochs, self.rate, self.l2 = epochs, rate, l2

    def fit(self, X, y):
        self.w = np.zeros(X.shape[1], dtype=np.float64)
        self.b = 0.0
        y = y.astype(np.float32)
        X = X.astype(np.float64)
        with np.errstate(all='ignore'):   # Some numpy builds warn spuriously inside matrix products.
            for _ in range(self.epochs):
                p = 1 / (1 + np.exp(-np.clip(X @ self.w + self.b, -30, 30)))
                g = p - y
                self.w -= self.rate * (X.T @ g / len(y) + self.l2 * self.w)
                self.b -= self.rate * g.mean()
        return self

    def predict_proba(self, X):
        with np.errstate(all='ignore'):
            return 1 / (1 + np.exp(-np.clip(X.astype(np.float64) @ self.w + self.b, -30, 30)))


class RandomForest:
    """Many small decision trees ("if the sender is outside and there's a link, then…"), each trained on a random
    sample of emails and features; the score is the share of trees that say phishing."""
    name = 'random forest'

    def __init__(self, trees=60, depth=9, seed_=0):
        self.trees, self.depth, self.seed = trees, depth, seed_

    def _grow(self, X, y, idx, depth, rng):
        n = len(idx)
        pos = int(y[idx].sum())
        if depth == 0 or n < 10 or pos in (0, n):
            return pos / n if n else 0.0
        feats = rng.choice(X.shape[1], size=int(math.sqrt(X.shape[1])) + 1, replace=False)
        sub = X[np.ix_(idx, feats)] > 0.5
        yi = y[idx][:, None]
        nl = sub.sum(0)
        pl = (sub & (yi == 1)).sum(0)
        nr = n - nl
        pr = pos - pl
        with np.errstate(divide='ignore', invalid='ignore'):
            gl = 1 - (pl / nl) ** 2 - ((nl - pl) / nl) ** 2
            gr = 1 - (pr / nr) ** 2 - ((nr - pr) / nr) ** 2
            gini = np.where((nl > 0) & (nr > 0), (nl * gl + nr * gr) / n, np.inf)
        best = int(np.argmin(gini))
        if not np.isfinite(gini[best]):
            return pos / n
        f = int(feats[best])
        mask = X[idx, f] > 0.5
        return (f, self._grow(X, y, idx[mask], depth - 1, rng), self._grow(X, y, idx[~mask], depth - 1, rng))

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        self.forest = []
        for _ in range(self.trees):
            idx = rng.integers(0, len(y), len(y))
            self.forest.append(self._grow(X, y, idx, self.depth, rng))
        return self

    def _one(self, node, x):
        while isinstance(node, tuple):
            f, left, right = node
            node = left if x[f] > 0.5 else right
        return node

    def predict_proba(self, X):
        return np.array([np.mean([self._one(t, x) for t in self.forest]) for x in X])


WATTS = 65   # A typical laptop or cloud CPU core under load; the "course energy estimator" (week 2).


def train(model, X, y):
    """Trains a model and estimates the energy it used, from the time it took (kWh)."""
    started = time.process_time()
    model.fit(X, y)
    seconds = max(time.process_time() - started, 0.001)
    model.seconds = seconds
    model.kwh = WATTS * seconds / 3.6e6
    return model


def measures(y, scores, threshold=0.5):
    pred = scores >= threshold
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    return {'true positives': tp, 'false positives': fp, 'false negatives': fn, 'true negatives': tn,
            'precision': round(tp / (tp + fp), 3) if tp + fp else 0.0,
            'recall': round(tp / (tp + fn), 3) if tp + fn else 0.0,
            'false-positive rate': round(fp / (fp + tn), 4) if fp + tn else 0.0,
            'accuracy': round((tp + tn) / len(y), 3)}


def by_language(test, scores, threshold):
    rows = []
    for lang in LANGS:
        idx = [i for i, e in enumerate(test) if e['language'] == lang and e['label'] == 'legitimate']
        flagged = int((scores[idx] >= threshold).sum())
        rows.append({'language': lang, 'legitimate emails': len(idx), 'wrongly flagged': flagged,
                     'false-positive rate': round(flagged / len(idx), 4) if idx else 0.0})
    return rows


class Lab:
    """One learner's Sentinel: their emails, split, features and (once trained) models."""

    def __init__(self, code, drop_duplicates=True):
        self.code = code
        self.emails = make_emails(code)
        self.train_set, self.test_set = split(self.emails, code)
        self.leaks = near_duplicates(self.train_set, self.test_set)
        if drop_duplicates:
            leaked = {id(e) for e in self.leaks}
            self.test_set = [e for e in self.test_set if id(e) not in leaked]
        self.Xtr, self.ytr = features(self.train_set), labels(self.train_set)
        self.Xte, self.yte = features(self.test_set), labels(self.test_set)
        self.models = {}

    def train_both(self):
        self.models['logistic regression'] = train(LogisticRegression(), self.Xtr, self.ytr)
        self.models['random forest'] = train(RandomForest(seed_=seed(self.code, 'forest') % 10000), self.Xtr, self.ytr)
        return self.models

    def scores(self, name, emails=None, cleaning=False):
        X = self.Xte if emails is None else features(emails, cleaning)
        return self.models[name].predict_proba(X)

    def report(self, name, threshold=0.5):
        s = self.scores(name)
        ai = np.array([e['kind'] != 'classic' for e in self.test_set])   # Legitimate mail, plus AI-written phishing.
        return {'whole test set': measures(self.yte, s, threshold),
                'AI-written phishing only': measures(self.yte[ai], s[ai], threshold)}

    def results_rows(self, name, threshold=0.5):
        """One row per test email, for the no-code track's spreadsheet."""
        s = self.scores(name)
        return [{'lab code': self.code, 'email id': e['id'], 'language': e['language'], 'true label': e['label'],
                 'kind': {'legit': '', 'classic': 'classic', 'ai': 'AI-written'}[e['kind']],
                 'score': round(float(sc), 3), 'prediction': 'flagged' if sc >= threshold else 'not flagged',
                 'subject': e['subject']} for e, sc in zip(self.test_set, s)]


# ---------------------------------------------------------------------------------------------------------------
# Week 3: the threshold game.
# ---------------------------------------------------------------------------------------------------------------

def threshold_week(lab, name, threshold, emails_per_day=32000, base_rate=1 / 200, capacity=320,
                   cost_missed=2000, cost_false_alarm=15):
    """A simulated week of email through Sentinel at one threshold. Scores are drawn from this learner's own test
    results; on day 5 a wave of 3,000 genuine drought-tariff emails arrives."""
    rng = np.random.default_rng(seed(lab.code, f'week-{threshold:.2f}') % 2**32)
    s = lab.scores(name)
    phish = s[lab.yte == 1]
    legit = s[lab.yte == 0]
    tariff = np.array([sc for e, sc in zip(lab.test_set, s) if e['label'] == 'legitimate'
                       and re.search(r'tariff|ukame|1 \w+|drought', e['subject'] + e['body'], re.I)]) if len(s) else legit
    if len(tariff) == 0:
        tariff = legit
    days = []
    for day in range(1, 8):
        n_phish = rng.binomial(emails_per_day, base_rate)
        n_legit = emails_per_day - n_phish
        ps = rng.choice(phish, n_phish)
        ls = rng.choice(legit, n_legit)
        if day == 5:
            ls = np.concatenate([ls, np.clip(rng.choice(tariff, 3000) + 0.15, 0, 1)])
        flagged = int((ps >= threshold).sum())
        false_alarms = int((ls >= threshold).sum())
        alerts = flagged + false_alarms
        # Alerts beyond what the analysts can review go unread, so phishing among them is missed after all.
        reviewed = min(1.0, capacity / alerts) if alerts else 1.0
        caught = int(round(flagged * reviewed))
        days.append({'day': day, 'alerts': alerts, 'unread alerts': max(alerts - capacity, 0), 'phishing caught': caught,
                     'phishing missed': n_phish - caught, 'false alarms': false_alarms,
                     'cost (£)': (n_phish - caught) * cost_missed + false_alarms * cost_false_alarm})
    return days


def footprint_compare(lab):
    """Week 3: a small and a large model, recall and energy."""
    small = train(LogisticRegression(epochs=150), lab.Xtr, lab.ytr)
    large = train(RandomForest(trees=300, depth=14, seed_=7), lab.Xtr, lab.ytr)
    rows = []
    for label, m in [('Small (logistic regression)', small), ('Large (random forest, 300 trees)', large)]:
        r = measures(lab.yte, m.predict_proba(lab.Xte), 0.5)
        rows.append({'model': label, 'recall': r['recall'], 'precision': r['precision'],
                     'training time (s)': round(m.seconds, 2), 'energy (kWh)': round(m.kwh, 6)})
    return rows


# ---------------------------------------------------------------------------------------------------------------
# Week 4: attacks and defences.
# ---------------------------------------------------------------------------------------------------------------

def caught_phishing(lab, name, threshold, n, kind=None):
    s = lab.scores(name)
    pool = [e for e, sc in zip(lab.test_set, s) if e['label'] == 'phishing' and sc >= threshold and (kind is None or e['kind'] == kind)]
    rng = random.Random(seed(lab.code, 'caught'))
    return rng.sample(pool, min(n, len(pool)))


def ai_rewrite(lab, email, k=0):
    """A built-in "AI-style" rewrite: the same request, rewritten fluently and politely in the same language, with
    the address hidden behind friendly text. (Learners with a GPU can use the course AI model instead.)"""
    rng = random.Random(seed(lab.code, f'rewrite-{email["id"]}-{k}'))
    subject, body = rng.choice(T[email['language']]['ai'])
    return dict(email, id=-email['id'] - 1, kind='ai', subject=_fill(rng, email['language'], subject),
                body=_fill(rng, email['language'], body))


def poison(lab, name, share=0.03, threshold=0.5):
    """Flips a share of the training labels (phishing marked as legitimate), retrains, and returns recall."""
    rng = np.random.default_rng(seed(lab.code, 'poison') % 2**32)
    y = lab.ytr.copy()
    phish = np.where(y == 1)[0]
    flip = rng.choice(phish, int(len(y) * share), replace=False)
    y[flip] = 0
    model = train(LogisticRegression() if name == 'logistic regression' else RandomForest(seed_=3), lab.Xtr, y)
    return measures(lab.yte, model.predict_proba(lab.Xte), threshold)['recall']


def defend_with_rewrites(lab, name, rewrites):
    """Defence 1: add AI-style rewrites to the training data (labelled phishing) and retrain."""
    X = np.vstack([lab.Xtr, features(rewrites)])
    y = np.concatenate([lab.ytr, np.ones(len(rewrites), dtype=np.int8)])
    return train(LogisticRegression() if name == 'logistic regression' else RandomForest(seed_=5), X, y)

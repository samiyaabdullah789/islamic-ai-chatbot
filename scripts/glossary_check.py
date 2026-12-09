"""
Translate one short sentence per fiqh term and flag the ones IndicTrans2
gets wrong, so only those go into the glossary.

Usage (from the project root, with the IndicTrans venv; the app can keep running):
    venv_indictrans\\Scripts\\python scripts\\glossary_check.py
    venv_indictrans\\Scripts\\python scripts\\glossary_check.py --device cpu

Writes evals/results/glossary_check_<time>.md. Reads and writes nothing else.
"""

import sys
import time
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "app" / "translation"))
import indictrans_worker as worker  # noqa: E402

RESULTS_DIR = BASE_DIR / "evals" / "results"

# (English term, test sentence, accepted Urdu words; any one counts as right)
CHECKS = [
    # Taharat
    ("ablution", "Bleeding from a wound invalidates the ablution.", ["وضو"]),
    ("ritual ablution", "You must renew your ritual ablution before prayer.", ["وضو"]),
    ("ritual bath", "The ritual bath is obligatory after menstruation ends.", ["غسل"]),
    ("purificatory bath", "She must take a purificatory bath.", ["غسل"]),
    ("dry ablution", "If water is not available, perform dry ablution.", ["تیمم"]),
    ("filth", "The filth must be washed from the clothes.", ["نجاست"]),
    ("impure", "Urine is impure.", ["ناپاک", "نجس"]),
    ("ritually pure", "The water remains ritually pure.", ["پاک"]),
    ("major ritual impurity", "A person in a state of major ritual impurity may not touch the Quran.", ["جنابت", "جنبی"]),
    ("minor ritual impurity", "Sleeping causes minor ritual impurity.", ["بے وضو", "حدث"]),
    ("ritual impurity", "Ritual impurity prevents the validity of prayer.", ["ناپاکی", "نجاست", "حدث"]),
    ("menstruation", "A woman does not pray during menstruation.", ["حیض", "ماہواری"]),
    ("post-natal bleeding", "The maximum duration of post-natal bleeding is forty days.", ["نفاس"]),
    ("irregular bleeding", "Irregular bleeding does not prevent prayer.", ["استحاضہ"]),
    ("pre-seminal fluid", "Pre-seminal fluid invalidates the ablution.", ["مذی"]),
    ("semen", "The emission of semen necessitates a bath.", ["منی"]),
    ("footgear", "Wiping over valid footgear is permitted.", ["موزے", "موزوں"]),
    ("leather socks", "He wiped over his leather socks.", ["موزے", "موزوں"]),
    ("wiping", "Wiping over the head is part of ablution.", ["مسح"]),
    ("private parts", "Touching the private parts does not break ablution.", ["شرمگاہ"]),
    ("nakedness", "A woman's nakedness must be covered in prayer.", ["ستر"]),
    # Salah
    ("ritual prayer", "The ritual prayer has five daily times.", ["نماز"]),
    ("prostration of forgetfulness", "Perform the prostration of forgetfulness at the end.", ["سجدہ سہو", "سجدۂ سہو"]),
    ("prostration", "Place your forehead on the ground in prostration.", ["سجدہ", "سجدے"]),
    ("bowing", "Recite the glorification while bowing.", ["رکوع"]),
    ("cycles of prayer", "The Fajr prayer has two cycles of prayer.", ["رکعت"]),
    ("call to prayer", "Repeat the words of the call to prayer.", ["اذان"]),
    ("Friday prayer", "The Friday prayer is obligatory for men.", ["جمعہ"]),
    ("Friday sermon", "Do not talk during the Friday sermon.", ["خطبہ", "خطبۂ"]),
    ("funeral prayer", "The funeral prayer is a communal obligation.", ["جنازہ"]),
    ("congregational prayer", "Congregational prayer has a greater reward.", ["جماعت"]),
    ("traveler", "A traveler shortens the four-unit prayers.", ["مسافر"]),
    ("shortened", "The prayer is shortened during travel.", ["قصر"]),
    # Fasting, zakat, hajj
    ("body cavity", "The fast is broken when something enters the body cavity.", ["جوف"]),
    ("expiation", "Breaking the fast deliberately requires expiation.", ["کفارہ"]),
    ("expiatory payment", "An elderly person who cannot fast gives an expiatory payment.", ["فدیہ"]),
    ("zakatable minimum", "Zakat is due once wealth reaches the zakatable minimum.", ["نصاب"]),
    ("pilgrimage", "The pilgrimage is obligatory once in a lifetime.", ["حج"]),
    ("lesser pilgrimage", "He performed the lesser pilgrimage in Ramadan.", ["عمرہ"]),
    ("vow", "Fulfilling a vow is necessary.", ["نذر", "منت"]),
    ("oath", "Breaking an oath requires expiation.", ["قسم"]),
    ("break the fast", "Eating deliberately will break the fast.", ["روزہ ٹوٹ", "روزہ توڑ", "روزہ باطل", "روزہ فاسد"]),
    ("invalidate", "Injections do not invalidate the fast.", ["باطل", "فاسد", "نہیں ٹوٹ", "نہیں توڑ"]),
    ("nullify", "Vomiting a mouthful will nullify the ablution.", ["باطل", "ٹوٹ", "توڑ"]),
    ("render invalid", "This does not render the fast invalid.", ["باطل", "فاسد", "نہیں ٹوٹ", "نہیں توڑ"]),
    # Rulings
    ("permissible", "It is permissible to pray in shoes.", ["جائز"]),
    ("impermissible", "It is impermissible to backbite.", ["ناجائز", "حرام"]),
    ("lawful", "This meat is lawful to eat.", ["حلال"]),
    ("unlawful", "Drinking alcohol is unlawful.", ["حرام"]),
    ("obligatory", "Fasting in Ramadan is obligatory.", ["فرض"]),
    ("personal obligation", "Learning the basics of prayer is a personal obligation.", ["فرض عین", "فرضِ عین"]),
    ("communal obligation", "Washing the dead is a communal obligation.", ["فرض کفایہ", "فرضِ کفایہ"]),
    ("recommended", "It is recommended to use a toothstick.", ["مستحب", "مسنون"]),
    ("confirmed sunna", "Two units before Fajr are a confirmed sunna.", ["مؤکدہ", "موکدہ"]),
    ("disliked", "It is disliked to sleep after Fajr.", ["مکروہ"]),
    ("prohibitively disliked", "Praying at sunrise is prohibitively disliked.", ["مکروہ تحریمی"]),
    ("slightly disliked", "Talking after Isha is slightly disliked.", ["مکروہ تنزیہی"]),
    ("invalid", "A prayer without ablution is invalid.", ["باطل", "فاسد"]),
    ("valid", "The prayer is valid.", ["درست", "صحیح", "ادا"]),
    # Nikah, talaq, inheritance
    ("marriage contract", "Two witnesses are needed for the marriage contract.", ["نکاح"]),
    ("dowry", "The husband must pay the dowry.", ["مہر"]),
    ("waiting period", "A divorced woman observes a waiting period.", ["عدت"]),
    ("unmarriageable kin", "She may travel with her unmarriageable kin.", ["محرم"]),
    ("guardian", "The consent of the guardian is required.", ["ولی"]),
    ("divorce", "He pronounced one divorce.", ["طلاق"]),
    ("revocable divorce", "A revocable divorce allows the husband to return.", ["رجعی"]),
    ("irrevocable divorce", "An irrevocable divorce ends the marriage.", ["بائن", "بائنہ"]),
    ("inheritance", "The daughter has a share in the inheritance.", ["میراث", "وراثت", "ترکہ"]),
    ("heirs", "The estate is divided among the heirs.", ["ورثاء", "ورثا", "وارث"]),
    ("bequest", "A bequest cannot exceed one third.", ["وصیت"]),
    # Aqeedah, akhlaq, usul
    ("supplication", "Supplication is the essence of worship.", ["دعا"]),
    ("remembrance", "Remembrance of Allah brings peace to the heart.", ["ذکر", "یاد"]),
    ("repentance", "Sincere repentance erases sins.", ["توبہ"]),
    ("misgivings", "Ignore baseless misgivings about your ablution.", ["وسوس"]),
    ("disbelief", "Mocking the religion is disbelief.", ["کفر"]),
    ("disbeliever", "He does not become a disbeliever by this.", ["کافر"]),
    ("polytheism", "Polytheism is the greatest sin.", ["شرک"]),
    ("apostasy", "Apostasy invalidates one's marriage.", ["ارتداد", "مرتد"]),
    ("innovation", "Every reprehensible innovation is misguidance.", ["بدعت"]),
    ("backbiting", "Backbiting is a major sin.", ["غیبت"]),
    ("usury", "Usury is strictly forbidden.", ["سود", "ربا"]),
    ("interest", "Taking interest from a bank loan is forbidden.", ["سود", "ربا"]),
    ("jurists", "The jurists differed on this issue.", ["فقہا", "فقہاء"]),
    ("sacred law", "The sacred law permits this.", ["شریعت", "شرع"]),
    ("legal standard", "The legal standard is that something enters the body.", ["شرعی"]),
    ("consensus", "There is scholarly consensus on this ruling.", ["اجماع"]),
    ("analogy", "The ruling is based on analogy.", ["قیاس"]),
    ("narration", "This narration is found in Sahih Muslim.", ["روایت", "حدیث"]),
    ("rigorously authentic", "The hadith is rigorously authentic.", ["صحیح"]),
    ("weak", "This hadith is weak.", ["ضعیف"]),
    ("fabricated", "This hadith is fabricated.", ["موضوع", "من گھڑت"]),
    ("sacrifice", "The Eid sacrifice is necessary for those who can afford it.", ["قربانی"]),
]


def ok(urdu, accepted):
    return any(word in urdu for word in accepted)


def main():
    if "--device" in sys.argv:
        worker.DEVICE = sys.argv[sys.argv.index("--device") + 1]
    else:
        worker.DEVICE = "cuda"
    start = time.perf_counter()
    sentences = [sentence for _, sentence, _ in CHECKS]
    raw = worker._translate(sentences, worker.EN_UR_MODEL, "eng_Latn", "urd_Arab")
    app = [worker.to_urdu(sentence) for sentence in sentences]

    rows, wrong = [], []
    for (term, sentence, accepted), raw_urdu, app_urdu in zip(CHECKS, raw, app):
        raw_ok, app_ok = ok(raw_urdu, accepted), ok(app_urdu, accepted)
        if not app_ok:
            wrong.append(term)
        rows.append(
            f"| {'OK' if app_ok else 'WRONG'} | {'OK' if raw_ok else 'WRONG'} | {term} "
            f"| {' / '.join(accepted)} | {app_urdu} | {raw_urdu} |"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"glossary_check_{datetime.now():%Y%m%d_%H%M%S}.md"
    out.write_text(
        "# Glossary check\n\n"
        f"{len(CHECKS)} terms, {len(wrong)} wrong in the app output, "
        f"{time.perf_counter() - start:.1f}s on {worker.DEVICE}.\n\n"
        f"Wrong: {', '.join(wrong) or 'none'}\n\n"
        "App = to_urdu (what users see). Raw = IndicTrans2 alone.\n\n"
        "| App | Raw | Term | Expected | App Urdu | Raw Urdu |\n|---|---|---|---|---|---|\n"
        + "\n".join(rows) + "\n",
        encoding="utf-8",
    )
    print(f"{len(wrong)} of {len(CHECKS)} terms wrong. Report: {out}")


if __name__ == "__main__":
    main()

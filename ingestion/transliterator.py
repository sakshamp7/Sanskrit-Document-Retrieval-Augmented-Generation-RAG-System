from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate

def to_devanagari(text):
    try:
        return transliterate(text, sanscript.ITRANS, sanscript.DEVANAGARI)
    except:
        return text

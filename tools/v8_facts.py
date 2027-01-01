"""Rule-based listing facts from English, Malay and Chinese descriptions.

Each fact is 'yes', 'no' or None (not mentioned). The rules are heuristics and
have not been checked by a person.
"""
import re

# fact: (pattern for yes, pattern for an explicit no)
RULES = {
    'good_with_children': (r'good with (kids|children)|child[- ]friendly|mesra (dengan )?(budak|kanak)',
                           r'not (good|suitable) (with|for) (kids|children)|no (kids|children)|不适合(小孩|儿童)'),
    'good_with_cats': (r'good with (other )?cats|gets? along with (other )?cats|mesra (dengan )?kucing',
                       r'not (good|friendly) with cats|(does not|doesn\'?t) (like|get along with) cats'),
    'good_with_dogs': (r'good with (other )?dogs|gets? along with (other )?dogs|mesra (dengan )?anjing',
                       r'not (good|friendly) with (other )?dogs|(does not|doesn\'?t) (like|get along with) (other )?dogs'),
    'friendly': (r'friendly|affectionate|manja|jinak|loving|亲人|温顺|友善',
                 r'not friendly|unfriendly|tak jinak|tidak jinak|不亲人'),
    'shy': (r'\bshy\b|timid|scared|fearful|penakut|胆小|害羞', None),
    'aggressive': (r'aggressive|garang|bites\b|凶', r'not aggressive|non[- ]aggressive|tak garang|不凶'),
    'playful': (r'playful|active|suka (ber)?main|活泼|爱玩', None),
    'toilet_trained': (r'(toilet|litter|potty|house)[- ]?(trained|train)\b|pandai (berak|kencing|guna pasir)|会用猫砂|定点(大小便|上厕所)',
                       r'not (yet )?(toilet|litter|potty|house)[- ]?trained|belum (pandai|terlatih)'),
    'needs_medical': (r'medication|surgery|injur|wound|chronic|fracture|limp|paraly|blind|deaf|sakit|cedera|patah|受伤|手术|生病', None),
    'indoor_only': (r'indoor(s)? only|keep (him|her|them|it) indoor|no (outdoor|free[- ]roam)|jangan lepas|室内(饲养|养)', None),
    'screening': (r'home (visit|check)|interview|adoption (form|agreement|contract)|screening|serious adopter|temu ?duga|领养(条件|协议|表格)', None),
    'experienced_owner': (r'experienced (owner|adopter)|有经验', None),
    'transport_offered': (r'can deliver|delivery (available|can be)|we (can )?(deliver|send)|boleh hantar|可以?送', None),
    'self_collect': (r'self[- ]?(collect|pick)|must (collect|pick)|ambil sendiri|自取|自己来接', None),
    'urgent': (r'urgent|asap|as soon as possible|segera|moving (house|out)|evict|abandon|dumped|buang|紧急|急(需|着)?(领养|送)|被丢弃|被遗弃', None),
    'money_asked': (r'adoption fee|deposit|reimburse|RM ?\d+|bayaran|押金|领养费',
                    r'(no|without) (adoption )?(fee|deposit|charge)|free (of charge|adoption|to (a )?good)|percuma|免费'),
    'bonded': (r'adopt(ed)? together|bonded|come(s)? as a pair|must (be )?adopt(ed)? (as )?(a )?pair|一起领养', None),
    'contact_given': (r'whats ?app|\bsms\b|\bcall\b|\bpm me\b|email|hubungi|联系|电话|01\d[- ]?\d{3}', None),
}
COMPILED = {name: tuple(re.compile(p, re.I) if p else None for p in pair) for name, pair in RULES.items()}


def facts(text):
    text = text if isinstance(text, str) else ''
    found = {}
    for name, (yes, no) in COMPILED.items():
        rest, value = text, None
        if no is not None and no.search(text):
            # Remove the negated phrase so that "not friendly" does not also read as "friendly".
            rest, value = no.sub(' ', text), 'no'
        if yes.search(rest):
            value = 'yes'
        found[name] = value
    return found

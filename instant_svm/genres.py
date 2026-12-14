"""Balanced genre and writing-context schedule for the second family release."""

import random

# Ten different writing situations in each group. Cycle through all before repeating.
GROUPS = {
    "fiction": "detective novel excerpts|speculative fiction microstories|epistolary fiction|fairy tales|first-person adventure narratives|historical fiction dialogue|unreliable narrator monologues|fables with a moral|comic strip dialogue|choose-your-own-adventure passages",
    "performance": "screenplay scenes|stage directions|poetry stanzas|stand-up comedy routines|audio drama scripts|improv scene prompts|puppet show scripts|spoken word performances|dance rehearsal cues|audition sides",
    "personal": "postcards|condolence letters|wedding toasts|thank-you notes|informal party invitations|letters of apology|family group texts|personal classified ads|handwritten reminders|pen pal letters",
    "oral history": "oral history interviews|eyewitness recollections|memoir excerpts|family tree annotations|biographical timelines|obituaries|archival finding aids|historical plaque inscriptions|recorded reminiscences|local folklore retellings",
    "spoken interaction": "voicemail transcriptions|customer service call transcripts|town hall audience questions|interpreter dialogue|focus group exchanges|job interview answers|panel discussion exchanges|meeting interruptions|walking tour narration|conference Q&A transcripts",
    "digital culture": "live stream chat|short video captions|photo alt text|reaction GIF descriptions|community moderation appeals|fan theory posts|crowdfunding updates|online poll questions|forum thread titles|meme captions",
    "games": "board game rulebook excerpts|roleplaying character bios|video game quest objectives|game item tooltips|puzzle clues|playtest feedback|fictional world lore entries|achievement descriptions|esports match recaps|game master narration",
    "interfaces": "app push notifications|form validation errors|onboarding walkthroughs|settings page descriptions|accessibility hints|empty state messages|consent dialog copy|in-app purchase prompts|voice assistant replies|search autocomplete suggestions",
    "structured data": "JSON event records|CSV rows with column headers|YAML configuration snippets|structured calendar entries|data dictionary definitions|spreadsheet cell annotations|key-value telemetry readings|database schema descriptions|data quality exception reports|table footnotes",
    "software operations": "unit test names and assertions|stack trace excerpts|build pipeline output|package manifest entries|feature flag descriptions|pull request summaries|deprecation warnings|command line help text|software localisation strings|service dependency inventories",
    "civic life": "council motions|public consultation responses|ballot measure summaries|planning permission applications|petition statements|committee hearing transcripts|constituent letters|municipal budget justifications|public records requests|zoning appeal statements",
    "law and administration": "court opinion excerpts|witness statements|patent claims|trademark descriptions|arbitration summaries|statutory definitions|licence application forms|affidavit paragraphs|regulatory impact assessments|records retention schedules",
    "finance": "invoice line items|purchase orders|expense reimbursement claims|earnings call excerpts|accounting journal entries|budget variance explanations|payment receipts|insurance claim narratives|fund performance commentary|audit findings",
    "commerce": "coupon terms|brand slogans|rental enquiries|return authorisation forms|supplier quotations|negotiation exchanges|procurement bid abstracts|warranty exclusions|customer loyalty statements|subscription cancellation screens",
    "education": "exam questions|marking rubrics|teacher report card comments|tutor feedback|flashcards|textbook exercises|course syllabi|student reflections|lab report conclusions|scholarship application essays",
    "research": "figure captions|study limitations paragraphs|field notebook entries|interview coding memos|literature review excerpts|survey methodology sections|statistical results paragraphs|observation logs|conference poster summaries|bibliographic annotations",
    "media": "editorials|letters to the editor|fact-check verdicts|press corrections|investigative reporting excerpts|photojournalism captions|headline tickers|documentary subtitles|weather forecasts|magazine advice columns",
    "transport": "railway platform announcements|baggage claim reports|taxi dispatch messages|parking permit conditions|vehicle service histories|boarding passes|cycle route directions|road closure signs|flight delay compensation claims|freight waybills",
    "field work": "agricultural crop journals|wildlife sighting reports|geological survey notes|water meter records|construction site diaries|building survey findings|equipment handover notes|warehouse picking slips|gardening almanac entries|environmental monitoring bulletins",
    "arts and craft": "knitting patterns|artwork provenance notes|concert programme notes|sheet music annotations|fashion lookbook captions|gallery acquisition proposals|photography contact sheet notes|pottery workshop instructions|artist statements|architectural project briefs",
}
COMPACT = {
    "mobile messages": "SMS replies|missed call notifications|calendar RSVP messages|delivery instructions|chat away statuses|emoji reactions with text|voice search queries|group chat nicknames and bios|microblog replies|text message autocorrections",
    "public spaces": "shop window signs|door placards|lost and found tags|shelf labels|festival wristband text|cafe chalkboard specials|trail markers|information kiosk buttons|public address chimes and captions|handwritten market stall prices",
    "work queues": "kanban card titles|email subject lines|file and folder names|spreadsheet column headings|timesheet abbreviations|shift change notes|printer display messages|appointment confirmations|shared inbox labels|approval stamps",
    "short reference": "dictionary usage examples|index entries|map legend keys|glossary definitions|abbreviation expansions|image metadata tags|crossword hints|pronunciation notes|footnote citations|atlas gazetteer entries",
}
EXTENDED = {
    "narrative nonfiction": "travel memoir paragraphs|nature writing essays|sports profiles|longform food criticism|personal essays|historical narrative passages|architectural criticism|behind the scenes accounts|science journalism features|oral storytelling transcripts",
    "professional correspondence": "cover letter paragraphs|editorial decision letters|recommendation letters|supplier dispute letters|mentoring feedback letters|project postmortem narratives|consultant proposals|project handover emails|charity appeal letters|conference speaker invitations",
}
SHORT_GENRES = {name for group in COMPACT.values() for name in group.split("|")}
EXTRA_GROUPS = {**COMPACT, **EXTENDED}

LENSES = [
    "speaker intent",
    "implied attitude",
    "who benefits",
    "request versus completed action",
    "causality",
    "chronology",
    "conditions and exceptions",
    "approval versus refusal",
    "a change from a prior state",
    "reported versus firsthand evidence",
    "uncertainty",
    "cost or quantity",
    "comparison",
    "obligation versus suggestion",
    "place or movement",
    "humour or irony",
    "named versus anonymous roles",
    "resource constraints",
    "consequences",
    "layout or punctuation",
    "a promise",
    "counterfactuals",
    "access or availability",
    "time sensitivity",
    "ownership",
    "a correction",
    "explicit versus inferred reasons",
]
CONTEXTS = [
    "a coastal town",
    "a small independent organisation",
    "a big city",
    "a family or household",
    "a cultural exchange",
    "a change of plans",
    "an unexpected discovery",
    "a deadline",
    "a hobby community",
    "a disagreement",
    "a rural area",
    "a newcomer",
    "an old tradition",
    "a collaborative project",
    "an unfamiliar place",
    "a local competition",
    "a busy season",
    "learning something",
    "a shared resource",
    "a delay",
    "an unusual object",
    "a transition",
    "a temporary arrangement",
    "a public gathering",
    "an anniversary",
    "a new responsibility",
    "a festival",
    "restoration",
    "a delivery",
    "a misunderstanding",
    "a relocation",
    "a reunion",
    "a surprise",
    "a small mistake",
    "a missing item",
    "limited resources",
    "a remote community",
    "an early morning",
    "a personal milestone",
    "an experiment",
    "a handover",
    "a first attempt",
]
VARIETIES = [
    "British",
    "American",
    "Australian",
    "Indian",
    "Canadian",
    "Irish",
    "New Zealand",
    "international",
]


def schedule(groups=GROUPS):
    rng = random.Random(3941)
    genres = [name for group in groups.values() for name in group.split("|")]
    contexts = {g: rng.sample(CONTEXTS, len(CONTEXTS)) for g in genres}
    for _ in CONTEXTS:
        rng.shuffle(genres)
        for genre in genres:
            yield genre, contexts[genre].pop()


def prompt(i, genre, topic):
    rng = random.Random(i)
    x, y = rng.sample(LENSES, 2)
    style = rng.choice(VARIETIES)
    message = f"""Create original synthetic English classification data in the genre of {genre}. Produce actual specimens of this form, not descriptions of it. Respect formatting, line breaks, conventions and vocabulary. Where appropriate draw on {style} English, without stereotypes. Inspiration: {topic}. Choose plausible subject matter native to the form. Vary settings within the batch. Fictional names and details only. No real personal data, dangerous instructions, credentials or explicit material.
Choose TWO independent binary properties within the genre. Make them useful, unambiguous and decidable from each text alone. Consider {x} and {y}, adapting to this genre. Do not use genre membership as a rule. Do not default to dates and prices. Avoid arbitrary keywords. Include challenging near misses. All four combinations should occur naturally.
Output one JSON object with "rules" and four arrays of texts. rules maps these keys to exactly FOUR short equivalent standalone instructions each: precise plain language, terse filter, informal question, realistic user request. Every wording must preserve scope. Never use placeholders like A or B in the output.
a: first predicate regardless of second
b: second predicate regardless of first
not_a: logical complement of first including unrelated texts
not_b: logical complement of second including unrelated texts
both: requires both predicates
either: at least one including both
a_only: first but excluding second
b_only: second but excluding first
Each of the four other top-level keys "neither","a_only","b_only","both" holds 6 unique examples with exactly those true properties. Write all 24 from scratch with different voices and structures, no class labels. Vary lengths naturally for this genre from fragments to passages, at most 55 words each. Use realistic ellipses, shorthand, errors, dialogue or structured syntax when fitting. Balance style and length across classes. Do not signal absent evidence by stating that details are unspecified. Escape newlines correctly in JSON strings."""

    if genre in SHORT_GENRES:
        return message.replace(
            "Vary lengths naturally for this genre from fragments to passages, at most 55 words each.",
            "Use authentic terse fragments, usually 2 to 9 words each, minimum five characters. Avoid exposition. Include shorthand, symbols and rough edges as natural. Write compact detector instructions; each under 16 words.",
        )
    if any(genre in names.split("|") for names in EXTENDED.values()):
        return (
            message
            + "\nEach example should be a self-contained paragraph of 34-55 words. Include incidental detail and let the decisive clues appear in different positions. Where possible use implied meanings. Vary sentence structure and avoid reusing phrases from the rules."
        )
    return message


# Some generated batches were prose about a file rather than specimens of it.
# Reinforce the formats with subject matter where tabular records occur naturally.
FORMATS = {
    "CSV rows with column headers": "Every string must contain a 3-5 column CSV header, a newline, and exactly one CSV data row with matching field count. Use commas between fields, never within fields. Include the header in EACH text.",
    "JSON event records": "Every example string must itself parse as a JSON object with 3-5 keys. Vary the values of all fields. Escape the inner quotation marks for the outer JSON.",
    "YAML configuration snippets": "Each example string must be a parseable YAML mapping with 3-5 keys separated by newlines, with a space after each colon. Use no markdown.",
}
SOURCES = [
    "rental inventory",
    "invoice reconciliation",
    "gallery loans",
    "equipment calibration",
    "train departures",
    "course registration",
    "store returns",
    "livestock movement",
    "room bookings",
    "music licensing",
    "energy metering",
    "shipping labels",
    "museum accession",
    "mobile app usage",
    "subscription updates",
    "event registration",
    "garden maintenance",
    "sports fixtures",
    "volunteer rotas",
    "library circulation",
    "bus timetables",
    "catalogue updates",
    "project budgets",
    "ticket sales",
]


def structured_prompt(i, genre, topic):
    return (
        prompt(i, genre, topic)
        + "\nFormat is essential. "
        + FORMATS[genre]
        + (
            " Select rules over different fields. Sharing a schema is required here and is not template copying."
            " Use diverse contents, including varied categorical values, concise notes, quantities and statuses."
        )
    )

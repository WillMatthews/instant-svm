"""Render the fixed, test-only V3 challenge. No models, network or paid services.

Run python experiments/v3_challenge.py [--check] [--against PATH ...].
Each block gives one task ID followed by four lines of pipe-separated fields:
three descriptions, six matches, four near misses, two unrelated negatives.
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "evals/v3_challenge.jsonl"
FIELDS = {"descriptions": 3, "positives": 6, "hard_negatives": 4, "easy_negatives": 2}

# Each block describes an independent task. No substitutions or recycled examples.
GROUPS = {
    "word_senses": """
pitch_music
Detect references to how high or low a sound is.|Does this concern a sound's pitch?|Musical or acoustic pitch
The top string is a semitone flat.|The kettle whistles higher as the water heats up.|She took the chorus down an octave for me.|That hum is somewhere between B and C.|Tune the fork to 442 Hz for tonight.|I can hear the note sliding upwards.
Let's pitch the story to a local station.|For the encore the drummer played twice as loud.|The football pitch is waterlogged again.|The singer missed the beat by a fraction.
Fold the towels into thirds.|The shuttle has reached Birch Quay.

port_harbour
Find mentions of a place where ships berth or load cargo.|Is a maritime port or docking place referenced?|Harbours and shipping terminals
Containers queued at the east quay from dawn.|The tug headed back to its berth.|We spent two nights in a little fishing harbour.|Passengers must collect bags at the ferry terminal.|Port dues rose again at Stonehaven Docks.|Two cruise ships shared the new pier today.
There's sediment at the bottom of this vintage port.|Hold your paddle on the port side.|The laptop has one charging port left.|Our ferry listed sharply to starboard.
A robin found the crumbs.|The matinee ends just before five.

draft_text
Select references to a preliminary version of a written document.|Does it mention an unfinished version of a text?|Written drafts
I sent the rough copy of chapter six to Ana.|First pass at the lease attached for comments.|My speech is still a work in progress on paper.|The editor marked up an early manuscript.|The committee circulated a draft of the minutes.|Read the provisional wording before we publish.
Seal the draft under that blue door.|A second-round draft pick joins the squad.|The bank draft arrived by courier.|The final signed lease is in the vault.
Roast the squash in quarters.|Birch pollen peaks in April.

cell_biology
Identify references to individual biological cells or cell types.|Is a living organism's cellular unit or a type of cell mentioned?|Biological cells
The onion skin showed neat rows of brick-shaped cells.|A single neuron can have many branches.|Red blood cells crowded the slide.|One yeast cell budded while I watched.|The guard cells in this leaf are easy to spot.|Each sperm has a little tail.
Our solar cell produces less in the shade.|Shade every other cell in column F.|The prison cell had a high window.|That cell tower serves three villages.
The parcel weighed nine ounces.|I sharpened two blue pencils.

bank_river
Find descriptions of the land immediately beside a river or stream.|Is the edge of a flowing watercourse mentioned?|Riverbanks and stream banks
The creek has eaten away its western bank.|We picnicked on the grassy lip of the brook.|Floodwater climbed both sides of the river.|Otters dug beneath the muddy stream bank.|A willow leans over the river from its near shore.|Steps run down the river embankment to the ferry.
A bank of cloud rolled over the valley.|The credit union bought our old bank building.|The pond has a steep grassy shore.|The plane began a gentle bank above the river.
These socks come in pairs.|The jury chose the bronze sculpture.

seal_animal
Flag references to seals as marine mammals.|Does the text mention the animal called a seal?|Seal sightings or mentions
Harbour seals haul out on the sandbar at low tide.|The grey seal pup sneezed into the surf.|One elephant seal took up most of the beach.|A ringed seal surfaced at the ice edge.|The guide counted eleven spotted seals from the launch.|Fish scraps attracted a colony of fur seals.
Fit a rubber seal around the hatch.|The mayor's seal is embossed in blue.|Can you seal these fish portions before freezing?|A dolphin followed the trawler home.
Attendance fell by six.|Insert the bobbin with the thread pointing left.

match_fire
Select references to matches used for lighting fires.|Does this refer to a matchstick or a box of them?|Fire-lighting matches
One strike on the box and the match flared.|The last match snapped before I could light the candle.|A wet matchbook lay beside the stove.|Pack waterproof matches for the campfire.|I found three spent matchsticks near the grate.|A single wooden match lit every lantern.
The fabric is a perfect colour match.|A late goal decided the match.|I lit the wick with a battery lighter.|Match each flame symbol to a warning card.
Her bicycle has cream tyres.|The post office opens at ten.

spring_coil
Identify a mechanical spring that stores and releases force.|Is there a spring acting as an elastic machine part?|Mechanical springs
The mattress coils creak whenever I turn.|A return spring pulls the lever upright.|Wind the mainspring before setting the hands.|The clip has lost tension in its tiny spring.|Fit a softer leaf spring to the cart.|A compressed coil popped out of the pen.
Our spring water comes from the hillside.|We open the workshop again in spring.|The deer can spring over this fence.|A copper wire coil sits inside the speaker.
She practises calligraphy after work.|Add the lentils once the pot boils.

current_water
Detect references to a directional flow of water.|Does it describe water moving in a current?|Water currents
The tide carried our buoy towards the bridge.|A strong undertow dragged the kelp seaward.|The river flows east through the gorge.|We paddled against the stream for hours.|Warm ocean currents skirt the islands.|Leaves drifted downstream in a thin line.
The current schedule includes a ferry stop.|The motor draws a steady current.|The pond was perfectly still at sunrise.|A current of cold air slid under the door.
I wear reading glasses now.|The brass section enters on cue.

case_grammar
Find references to grammatical case in a language.|Does this discuss noun or pronoun case?|Grammatical case markings
The indirect object takes the dative here.|This ending marks the genitive plural.|Use the accusative form after that preposition.|Her dialect has lost most noun cases.|The nominative pronoun sounds odd in this sentence.|Our class practised the instrumental case today.
Please put the title in sentence case.|The prosecutor rested her case.|The violin case has a velvet lining.|This verb takes the past tense.
Tea is brewing on the counter.|The orchard yields late apples.
""",
    "speech_acts": """
offer_lift
Find messages offering to drive the recipient somewhere.|Is the writer volunteering to give the reader a lift?|Offers of a ride
I can run you to the station after lunch.|Want me to pick you up in the van?|There's room in my car if you need a way home.|I'll gladly drive you to rehearsal.|Say the word and I'll swing by to collect you.|Need a ride to the docks? I'm going that way.
Can you drive me to rehearsal?|I gave you a lift to the airport last year.|My neighbour might give you a ride.|Could I borrow your van for the move?
The trail was muddy in parts.|I found a better lemon cake recipe.

decline_invitation
Select messages turning down an invitation to attend an event.|Is the writer declining an invitation?|RSVP declining attendance
Thanks for inviting us but we'll miss the barbecue.|Count me out of the reunion this time.|I'd love to come to the reading, but I'm on shift.|Sorry Jules, the dinner clashes with my exam.|Please give my seat at the gala to someone else.|Regrets from both of us for your opening night.
Thanks for the invite, I'll know on Monday.|I can't wait to come to the barbecue.|The host has cancelled tonight's dinner.|Please decline the calendar invite on my behalf if I get delayed.
The courier took the side road.|My alarm runs on batteries.

ask_permission
Detect a writer asking permission for their own proposed action.|Is the speaker seeking consent to do something themselves?|First-person permission requests
Would it bother you if I opened the window?|May we use your sketch in our leaflet?|Mind if I bring my sister along?|Can I leave the bike by your gate overnight?|I'd like your approval before I share these figures.|Is it all right for us to record the rehearsal?
You have my permission to share the figures.|Could you open the window for me?|Am I required to bring my sister along?|She asked if she could record us.
The fruit bowl is empty.|Traces of blue paint remain.

retract_claim
Identify a speaker withdrawing their own earlier factual assertion.|Is the speaker taking back a claim they made?|Retractions of one's own claim
I said the bell was bronze. I was wrong about that.|Scratch my earlier claim that the roof leaks.|I take back what I said about the train being cancelled.|My post put the fair on Sunday in error. It's Saturday.|I withdraw my statement that nobody signed in.|Forget my message about the road being clear. I misread the map.
You said it was bronze but it's brass.|I stand by my estimate of forty guests.|I retract my offer to cover your shift.|Was I wrong about the train time?
The pear tree flowered early.|Bring a dry pair of socks.

ask_referral
Select requests for an introduction to someone else.|Is the writer asking to be put in touch with a third party?|Requests for introductions
Could you put me in touch with your violin teacher?|Please introduce us to whoever runs the market.|Would you connect me with the archive curator?|Any chance of an email introduction to your editor?|Can you arrange for me to meet your supplier?|I'd appreciate a warm intro to the choir director.
Who is your violin teacher?|I can introduce you to the curator.|Your editor and I met yesterday.|Please write a reference for my application.
I planted the mint in a tub.|The printer tray is almost full.

confirm_receipt
Find messages acknowledging that the sender has received a specific item or communication.|Does the writer confirm that something reached them?|Acknowledgements of receipt
Both samples landed on my desk this morning.|Got your note about the key, thank you.|We have the replacement part in hand now.|The signed sheets came through here just fine.|I've received the invitation and will reply tomorrow.|Your voice message reached me on the ferry.
Did my samples reach you?|I sent the signed sheets at four.|Let me know once you get the key.|The courier says mine should arrive tomorrow.
There's a starling on the railing.|Our school play needs a narrator.

offer_trade
Identify an offer to exchange one item or service for another without money.|Is the writer proposing a barter deal?|Barter offers
My spare camping mat for your folding chair?|I'll mend your jacket if you tune my bike.|Swap my front row ticket for two balcony seats?|I can give you seedlings in return for compost.|Trade you an hour of proofreading for a piano lesson.|Would you take a loaf of sourdough for those jars?
I'll sell the chair to you for a tenner.|Do you take card payments for lessons?|Yesterday we swapped our camping mats.|Keep the seedlings, I don't need anything in return.
The shelf is a little crooked.|A soft wind stirred the curtain.

remind_deadline
Detect a reminder about an existing deadline.|Is someone being reminded of an established due time?|Deadline reminders
Quick nudge, your survey answers are due Friday.|Don't forget that bids close at noon.|Just a reminder to file the forms before the tenth.|Last call for poster entries, tonight at eight.|Remember the library books have to go back by Thursday.|In case it slipped your mind, rent is due tomorrow.
We've moved the deadline from Friday to Monday.|When do bids close again?|Remind me to set a deadline for posters.|That form was due yesterday and now the portal is locked.
Warm the bowl before serving.|The stairs face the canal.

ask_explanation
Find direct requests for the reason behind an action or event.|Does the speaker ask someone to explain why something happened?|Requests for reasons
Why did you move the practice indoors?|Can you explain the delay in shipping?|What made the panel choose my proposal?|Please tell me why the fare went up.|How come the meeting ended so early?|I'd like to know what caused the screen to dim.
Can you explain how to dim the screen?|I know why the fare went up.|When did the panel meet?|She asked why practice was indoors.
The piano needs dusting.|Blue tiles line the hallway.

apology_responsibility
Identify apologies where the writer explicitly accepts responsibility.|Does the speaker apologise and own the mistake?|Apologies admitting fault
Sorry for the mess. I left the lid loose.|My apologies, the wrong address was my doing.|I owe you an apology for deleting your notes.|I messed up the count and I'm sorry.|Please forgive me for missing the deadline.|That was entirely my fault. I'm so sorry.
I'm sorry you had a bad day.|My fault, I counted the boxes twice.|We apologise for delays caused by the weather.|He apologised for his own mistake.
The clock loses a minute a week.|They ordered a second pot of tea.
""",
    "scope_and_evidence": """
rumour_only
Select reports explicitly attributed to rumour with no independent confirmation in the text.|Is an unverified rumour passed on as such?|Unconfirmed hearsay
Word around the rink is that the coach is leaving.|There's a rumour the footbridge will reopen in May.|I hear through the grapevine we're getting new uniforms.|People are whispering that a sequel is in production.|The café may be changing hands, or so the gossip goes.|An unverified story doing the rounds puts the prize at £500.
I heard a rumour about the bridge and the council just confirmed it.|I checked the rumour she left by reading her signed resignation.|My guess is that we'll get new uniforms.|The coach told me directly she was leaving.
Fresh pasta takes little time to cook.|The handrail is smooth oak.

observed_rain
Identify writers reporting that they personally witnessed rainfall.|Did the narrator directly see or feel rain falling?|Firsthand experience of falling rain
I watched the rain come down in sheets.|Raindrops hit my face as I crossed the square.|We stood in a downpour waiting for the tram.|I saw it drizzle all through the second half.|Rain soaked us on our walk home.|I held my palm out and felt the first drops of rain.
My neighbour says it rained here at lunch.|I saw the wet road and guessed it had rained.|They say I should expect rain tonight.|From my window I could see dark clouds rolling in.
The projector makes a soft click.|My bracelet has a bent clasp.

conditional_promise
Find commitments by the writer that depend on an explicit condition.|Does the writer promise an action only under a stated condition?|Conditional personal commitments
I'll cover the stall if you can get me a chair.|As long as the room is free, I'll host the reading.|Count on me to deliver the boxes provided the van starts.|I'll post the photos once everyone gives consent.|If we reach twenty entries, I'll put up a prize.|I'll take that shift on condition I can leave at six.
I'll deliver the boxes either way.|If the room is free, I might host the reading.|Will you take that shift if I leave early?|I promised to post the photos and already did.
The fabric fades in sunlight.|Rainwater collects in this hollow.

denied_by_subject
Find explicit denials of an allegation by the person or organisation accused.|Does the accused party directly reject a claim about itself?|Denials by accused parties
The club rejects allegations it sold the same seat twice.|Accused of hiding the ledger, Tavi said he had done no such thing.|I did not take your notebook, despite what you said about me.|The studio denies claims it copied the mural.|When blamed for the mix-up, Jo insisted she had labelled every parcel correctly.|The board called accusations that it fixed the vote entirely false.
A neighbour denied that Jo had mixed up the parcels.|The studio declined to comment on the copying allegation.|The board admitted it had fixed the vote.|Nobody accused Tavi of hiding the ledger.
The lift takes six people.|A brass band led the procession.

possible_cause
Select suggestions of a cause explicitly presented as uncertain.|Is a possible explanation offered with uncertainty?|Tentative causal explanations
The buzzing could be coming from a loose panel.|Perhaps a late frost damaged the blossoms.|One possible reason for the slump is weaker demand.|I suspect the black ink ran because the page was damp.|The stoppage may have resulted from a jammed wheel.|We think the sudden silence might be due to a flat battery.
A loose panel caused the buzzing, as our inspection confirmed.|We don't yet know what caused the stoppage.|The blossoms may be damaged.|Demand was weak and the figures fell that week.
My initials are sewn into the collar.|A goose crossed the path.

not_request
Select messages that ask for neither information nor action, even indirectly.|Is the message free of any direct or indirect request?|Messages asking nothing of the reader
I finished packing without any help.|I'm happy with the spare key I have.|The bakery shuts at two on Sundays.|Thanks for explaining the new timetable.|I wish I'd remembered my umbrella yesterday.|We already have every signature we need.
It would help if you could bring another key.|Any idea when the bakery closes?|I'd appreciate a look at that timetable.|One more signature, please.
Send me your new phone number.|What time does the lecture start?

quoted_question
Find a question presented as a direct quotation rather than merely reported indirectly.|Does the text quote someone's question verbatim?|Directly quoted questions
“Which door is it?” I asked the usher.|A child called out, “Are we there yet?”|Her note read, “Will the library open today?”|“Who told you?” was all he said.|The survey began with “Do you cycle to work?”|I still remember his first words, “Where can I hang my coat?”
She asked whether the library would open today.|Did he really say “the blue door”?|The child wondered if we were there yet.|“You cycle to work,” she said. Was she right?
My train was on time.|The cups are made of clay.

permission_not_duty
Detect an action explicitly allowed but not required of the reader.|Is the reader given permission to do something optional?|Optional actions expressly permitted
You may bring your own cup if you wish.|Attendance at either workshop is entirely up to you.|Feel free to skip the opening song.|You can include a photo, but it's optional.|Guests are welcome to wear costumes or ordinary clothes.|You are allowed to use pencil instead of ink.
You must bring your own cup.|Attendance is no longer optional.|You may not skip the opening song.|You can hear the choir from the lobby.
The river froze last winter.|Our map has two folds.

some_not_all
Identify explicit statements that some members of a group meet a condition and some do not.|Does the text establish a mixed outcome within one group?|Some but not all
Only three of our ten saplings survived.|Half the lamps worked and the others stayed dark.|Five runners finished the race but Ivo dropped out.|Two of the five boxes are empty, the rest are full.|A few guests stayed for coffee while others left straight away.|Both winners and losers came from our team.
At least three saplings survived.|All ten lamps worked this morning.|Not a single runner finished.|I can't say whether every box is empty.
The cottage overlooks the sea.|I collect old bus tickets.

cancelled_plan
Find an explicit decision to abandon a planned event without rescheduling it.|Has a planned event been called off with no replacement date indicated?|Events cancelled outright
The lantern walk is off this year.|We've scrapped the planned open day altogether.|Tonight's planetarium show has been cancelled.|The organisers pulled the boat race from the programme.|The chess final won't go ahead after all.|We decided against holding the autumn dance we had announced.
Tonight's show is off but your tickets are good for next Tuesday's replacement.|The chess final is postponed until we find a hall.|We might have to cancel the lantern walk.|The race survived a last-minute cancellation scare.
Pears ripen nicely in this bowl.|A small clock sits by the sink.
""",
    "logical_composition": """
tea_xor_coffee
Find orders requesting tea or coffee but not both beverages.|Is exactly one of tea and coffee ordered?|Orders for tea XOR coffee
One pot of breakfast tea for table nine.|A double espresso to go, please.|I'll have a coffee and two plain rolls.|Tea for two, no coffee this time.|Skip the tea and put me down for a latte.|Two mugs of green tea and a bagel, thanks.
An espresso for me and a black tea for Lin.|Tea and coffee for the whole table please.|I'll take both the iced coffee and the mint tea.|I can't decide between tea and coffee yet.
A bowl of olives to start.|Just sparkling water for us.

bike_no_motor
Select offers to sell a pedal bicycle that is not electric.|Is a non-electric bicycle being offered for sale?|Human-powered bikes for sale
Selling my pedal-only city bike for £80.|Road bicycle for sale, powered entirely by your legs.|My old pushbike needs a new owner, £45 cash.|For sale, conventional non-electric tandem in red.|£110 buys my pedal bike with no motor assist.|Acoustic mountain bike for sale, absolutely no electrics.
Selling a pedal-assist ebike with a new battery.|Wanted, an ordinary non-electric bicycle under £100.|Borrow my pushbike for the weekend at no charge.|My electric cargo bike is for sale with the motor switched off.
Sunflower seeds in paper packets, £2 each.|I teach evening pottery classes.

cats_and_dogs
Find housing listings explicitly permitting both cats and dogs.|Does the accommodation allow cats as well as dogs?|Homes welcoming cats and dogs
Up to one dog and two cats allowed in this flat.|Cottage to let, cats welcome and dogs too.|We take canine and feline tenants in both studios.|Dogs need a deposit here. Cats may stay free.|The lease permits indoor cats plus small dogs.|Rent this garden flat with your pup and your kitten.
Cats are welcome in the cottage, dogs aren't.|Small dogs accepted. Ask us about cats.|Residents must choose between keeping a cat and keeping a dog.|Both dogs and cats are prohibited in the studios.
The bus stops opposite the cinema.|Our cellar has stone steps.

refund_not_exchange
Find refund requests that do not also request an exchange or replacement.|Is money back requested without asking for a substitute item?|Refund only, no exchange request
Please return the purchase price to my card.|I'd rather have my money back than a new pair.|Can you refund this broken lamp and stop the delivery?|A full reimbursement please, I won't need a replacement.|Please reverse the charge for the missing booklet.|I want a refund for both shirts, not an exchange.
A refund or another lamp would be fine.|Please refund the red shirt and exchange the green one.|Could you swap these for a larger pair?|My refund arrived yesterday, thank you.
A new mural covers the west wall.|Our flight landed early.

print_or_audio
Select offers of a printed edition or an audiobook, including offers of both.|Is a physical book or a spoken recording of a book available?|Print books or audiobooks on offer
Order the hardback through any branch.|The unabridged narration is ready to download.|We stock both the paperback and the audio edition.|Pick up a large-print copy at the kiosk.|Listen to the complete novel in our app now.|Our little shop has clothbound copies left.
The ebook is available as a text-only download.|A printed edition is still under discussion.|We sell the soundtrack to the film adaptation.|The audiobook has been withdrawn from sale.
The curtain was made from linen.|There's chalk on the pavement.

indoor_free
Identify events explicitly described as both indoors and free to attend.|Is attendance free at an event taking place inside?|Free indoor events
No admission charge for the concert inside the town hall.|The indoor craft fair costs nothing to enter.|Join us in the upstairs classroom for a free talk.|Free entry to the dance in our heated pavilion's enclosed main room.|Our poetry reading takes place indoors and there's no ticket fee.|Drop into gallery room six for a demonstration at no cost.
The indoor fair costs £2 to enter.|A free outdoor concert on the town hall steps.|Free entry for the garden talk if it stays dry.|The indoor exhibition offers free parking with paid admission.
The parcel is wrapped in brown paper.|A swallow flew past at dusk.

weekday_no_weekend
Find services operating on at least one weekday and explicitly not on either weekend day.|Does this service run on weekdays only, with no Saturday or Sunday service?|Service limited to weekdays
The shuttle runs Monday through Friday only.|We deliver on Tuesdays and Thursdays and no other days.|The desk is open weekdays and closed all weekend.|Appointments every Friday only, never at weekends.|Laundry pickup every day except Saturday and Sunday.|This route operates on school weekdays alone.
Weekday buses plus one trip on Saturday.|Open on weekdays and by appointment on Sunday.|The counter operates weekends only.|We know the weekday schedule but weekend hours are pending.
The courtyard smells of jasmine.|I borrowed a green suitcase.

missing_or_damaged
Detect a delivery complaint about missing contents or damaged goods, including both.|Does the complaint concern missing items or damage to delivered goods?|Missing or damaged goods in a shipment
Our parcel was short two of the spoons.|The vase arrived with a crack down one side.|Only one of the two bowls came and it was chipped.|My box arrived empty despite the packing list.|The courier delivered a bent frame this morning.|Three puzzle pieces are missing from the set you shipped.
The carton was crushed but every item inside was fine.|The order arrived intact a week late.|You delivered all six plates in the wrong colour.|The delivery fee on my full order was too high.
The moon is rising over the mill.|The pianist wore red.

neither_sugar_milk
Identify drink orders explicitly ruling out both sugar and milk.|Does the order ask to leave out both milk and sugar?|Drink requests without milk or sugar
Tea please, no sugar and no milk.|A coffee without milk, and skip the sugar too.|I'll have the cocoa with neither sugar nor milk.|No milk or sugar in my iced tea, thanks.|Make that two coffees, both milk-free and sugar-free.|Leave out the sugar and the milk when you make mine.
Tea with milk but no sugar.|One sugar, no milk in my coffee.|Please leave the milk out of my tea.|Could I have mine without sugar?
Another basket of bread, please.|Is the window seat taken?

double_requirement
Find rules requiring a booking and a photo ID for entry.|Must entrants have both a reservation and photographic identification?|Entry requires booking plus photo ID
Reserve a slot and show photo ID on arrival. Both are mandatory.|No admission unless you've booked and brought photographic proof of identity.|All visitors need an advance booking and an ID card bearing their photograph.|Entry checks require a confirmed reservation alongside photo identification.|Bring your photo ID. Only prebooked guests will be let in.|You must book before coming and present a passport or other photo ID.
A reservation or photo ID is enough to get in.|Booking required. Photo ID is optional.|Walk-ins accepted with photographic identification.|A booking and an ID card without a photograph are sufficient.
The aquarium has a jellyfish tank.|I left the umbrella outside.
""",
    "time_and_quantity": """
under_ten
Find totals strictly below ten pounds sterling.|Is the total price less than £10?|Total under £10
The whole lot comes to £9.99.|Grand total, seven pounds fifty.|You owe 950 pence altogether.|That's £4.20 including the bag.|Everything together costs nine pounds and a penny.|Final bill £8 after the discount.
That comes to ten pounds exactly.|£10.01 including tax and delivery.|Each card is £6 and the total is £12.|The total will be at most £10, possibly exactly that.
The parcel weighs nine kilos.|The next train stops at Wren Hill.

at_least_three
Select reports of three or more people actually attending a meeting.|Were at least three people present at the meeting?|Meetings attended by 3+ people
The meeting had exactly three attendees.|Four of us turned up to the committee meeting.|The chair met with two other delegates.|All twelve invitees attended the briefing in person.|Jo, Sid and I held a planning meeting.|Attendance at the staff meeting reached double figures.
Only two of the three delegates attended the meeting.|The meeting room seats six, but nobody came.|Three people said they might attend next week.|I met alone with the chair on three occasions.
The lake has two islands.|My calendar is still in its wrapper.

before_noon
Find arrivals that actually happened before noon local time.|Did someone or something arrive in the morning before 12 pm?|Completed arrivals strictly before midday
We arrived at a quarter to twelve this morning.|The parcel reached our office at 11:59.|My train pulled in just after dawn.|The delegation got here at 7 am sharp.|Touchdown was recorded at 10:42 local time.|I reached the hotel two hours before midday.
The guests arrived at noon on the dot.|We reached the port at 12:01 pm.|They left before noon and arrived after lunch.|Her train is due here tomorrow morning.
This shell has pink stripes.|We need a fresh jar of jam.

later_schedule
Find events moved to a later time or date than originally scheduled.|Has the scheduled start been pushed back?|Rescheduled to start later
We've moved the class from Tuesday to Thursday of the same week.|Rehearsal now starts at 8 pm instead of 7 pm tonight.|Our opening was put back by a fortnight.|The 09:30 departure has been rescheduled for 10:15 today.|Tonight's talk will now take place tomorrow evening.|The start of the race is postponed until next month.
The class has been brought forward from Friday to Tuesday this week.|The talk still starts at seven but now runs later.|The race will start on time despite the rumours.|We are considering a delay to the opening.
Cold air settled in the valley.|My scarf has a fringe.

exactly_twice
Select actions performed exactly twice within a stated day.|Does an action occur exactly two times on the same day?|Two occurrences in one day
I rang the bell twice yesterday.|We checked the gauge at dawn and dusk today, and at no other time.|Two deliveries reached us on Monday, one early and one late.|I visited the kiln exactly twice last Friday.|The clock stopped on two occasions this morning and never again today.|On Sunday she called once before lunch and once after, two calls in total.
Starting tomorrow I plan to ring the bell twice a day.|We visited once on Monday and once on Tuesday.|They checked the gauge at least twice today.|Three deliveries arrived yesterday, two before noon.
The deck is made of cedar.|I prefer the plain design.

more_than_half
Find results where strictly more than half of all votes cast were in favour.|Did yes votes exceed 50 percent of the votes cast?|Strict majority voting yes
The motion received 51 yes votes out of 100 cast.|Seven voted for and five against, with no other votes.|Three quarters of all ballots backed the proposal.|The final tally was nine yes to eight no.|Of the twelve votes cast, ten supported the change.|A strict majority of voters who cast ballots voted yes.
The vote split evenly between yes and no.|Forty-nine percent of votes cast supported it.|Yes led with 45 percent in a three-way poll.|A majority of those surveyed predicted a yes result.
The microphone needs a new stand.|The shop sells postcards.

within_hour
Identify elapsed durations of one hour or less for a completed activity.|Was the task completed in at most sixty minutes?|Finished in 60 minutes or less
The repair took exactly one hour.|We finished the survey in fifty-nine minutes.|She wrapped up the job in half an hour.|I completed the walk in 3,000 seconds.|The test began at 14:15 and ended at 15:00 the same day.|The assembly was done in a quarter of an hour.
The repair took an hour and a minute.|We were still working after ninety minutes.|We hope to finish the survey within the hour.|An hour was allotted, but the test overran by ten minutes.
A squirrel reached the feeder.|Her name is on the plaque.

order_of_events
Find accounts where the narrator ate before boarding a train.|Did the speaker have food before getting on the train?|Narrator eats first, boards train later
I finished my sandwich and then climbed aboard the train.|Before we boarded the express we ate a quick lunch.|By the time I got on the train I'd already had supper.|We ate noodles at the station, then boarded our train.|I boarded the local train after eating an apple.|Breakfast came first for me, then it was onto the train.
I tucked into my sandwich once I was aboard the train.|We boarded the express, then ordered and ate lunch.|I bought a snack before boarding and saved it for later.|I watched Jo eat before she got on the train.
The vase is on the mantelpiece.|Our paddles are bright yellow.

decreased_count
Find observations of a count that has fallen relative to an earlier measurement.|Is the reported number lower than its previous value?|Observed decline in count
There were 18 nests this year, down from 23.|We counted four fewer bicycles than yesterday.|The waiting list shrank from forty names to nine.|Last month's sixty tickets became just fifty this month.|Only seven chairs remain where we once had a dozen.|The latest headcount is half the previous one.
Nest counts rose from 18 to 23.|The waiting list still has forty names.|We expect a lower headcount next year.|Seven chairs were counted, with no previous count available.
I prefer the oak finish.|The west door sticks in winter.

ends_in_five
Find numeric reference codes whose final digit is 5.|Does the all-digit reference number end in five?|Numeric references ending in 5
Ref 2035, filed under repairs.|Please quote reference 55 if you call.|Your reference number is 00015.|Reference 785 applies to the new batch.|Ref. 5 was the earliest one we issued.|The slip shows reference 915 beside the date.
Reference 501 is still open.|Our ref 2350 was created in May.|Please look up reference 1234 on shelf 5.|The reference code is 215B.
The sink tap drips at night.|The essays are in alphabetical order.
""",
    "genre_and_format": """
stage_exit
Identify script directions instructing a character to leave the stage.|Does a stage direction specify an exit?|Scripted stage exits
[Elio exits through the painted door.]|(Both sisters leave the stage in silence.)|Exit the porter, carrying a parcel.|[Nia slips offstage left while the bell rings.]|(The two dancers depart into the wings.)|[All except the clerk exit.]
ELIO: I must leave this place.|[The porter enters from the wings.]|(Nia points at the exit but stays put.)|The audience left the theatre by the rear doors.
Bring me two spare envelopes.|Moss covers the stones.

erratum_date
Find published corrections replacing an erroneous date or year with the correct date.|Does a correction supply a revised date for a previous error?|Errata correcting dates
Correction. The opening was on 6 May, not 7 May as printed.|Erratum for page nine. Read 14 June in place of 14 July.|Our previous issue dated the discovery to 1921 in error. The correct year is 1923.|We mistakenly listed Monday 2 March. The listing should say Tuesday 3 March.|A caption in yesterday's edition gave 4 April. It should have read 5 April.|Date correction to the bulletin. Replace 18 August with 18 September.
The meeting has moved from 6 May to 7 May by popular request.|Correction. The opening took place at the park, not the pier.|Our last issue gave the wrong date, which we are still checking.|Erratum dated 14 June. The author's first name is Tess.
Line the tray with baking paper.|A snowflake landed on my sleeve.

menu_price
Select menu entries that explicitly give the price of a soup.|Does a menu list a price for soup?|Priced soup menu items
Roast squash soup — £4.50|Today's specials • lentil soup £5 • apple tart £3|Cup of tomato soup, $3.25|Onion soup with croutons / €6|Miso soup (small) ¥320|SOUPS — Pea and mint 4 GBP
Today's soup — ask at the counter for price.|Soup available on request. Bread roll £1.|Recipe cost for six portions of soup, £5.|I paid £6 for the soup yesterday and loved it.
Blue bike helmet for sale.|Checkout closes at nine.

lost_item
Find lost-property notices from someone seeking a missing possession.|Is this a notice looking for a lost personal item?|Owner seeks lost belongings
LOST near north gate — my striped mitten. Please message if found.|Missing since choir practice, a silver flute case with my initials. Reward offered.|Has anyone seen my orange rucksack? Left on route 8 yesterday.|I left a sketchbook in the common room. Please return to desk C.|Lost watch, green strap, last seen at the pool. Ask for Leon.|Please help me find my spectacles, misplaced at the market today.
FOUND near north gate — striped mitten, claim at reception.|Unclaimed sketchbooks go to the office each Friday.|I lost my watch last week but found it this morning.|Missing tabby cat, please call if spotted.
She collects ceramic owls.|A cold breeze reached the terrace.

changelog_removed
Identify release notes announcing removal of an existing feature.|Does the release note say that functionality has been removed?|Feature removals in release notes
Version 4 removes the slide sorter.|Gone in this build — the export-to-fax option.|Release 8.1 drops support for voice bookmarks.|We retired the classic sidebar in today's update.|This release no longer includes batch renaming.|Change log, March build. Removed inline print preview.
The old sidebar is deprecated but still available.|Next year we plan to remove voice bookmarks.|Version 4 fixes a crash when removing slides.|Please remove inline print preview in the next release.
The garden path needs gravel.|I folded a paper crane.

bibliography_pages
Select bibliographic entries specifying a range of pages.|Does the citation include both ends of a page span?|Citations with page ranges
L. Pell (2014), Amber Grasses, Fen Review 8, pp. 11–29.|Mori, J. “Clay Roads.” Reed Journal 12 (2020), 93–107.|S. Kee, 2003. A map of fog. Valley Notes, vol. 2, pages 5 to 8.|T. Ula. Paper tides. In Lost Estuaries (2018), pp. 41–55.|Rook, H. (1996). Inland Bells, Grey Studies 7(1), 101–102.|M. Peri, Salt Lanterns, Light Quarterly 3, 2024, pp. 7-16.
Pell, L. (2014). Amber Grasses, Fen Review 8, p. 11.|Mori, J. Clay Roads. Reed Journal, volumes 12–14.|Kee, S. A map of fog. Bristol, Leaf Press, 2003. 188 pages.|Please proofread pages 41 to 55 before lunch.
The plum tree needs pruning.|This bus serves the harbour.

postcard_greeting
Identify postcard-style greetings that name the place the sender is visiting.|Does this greeting tell you where the traveller is sending it from?|Travel greetings from a named place
Greetings from misty Dunbar! Wish you were here.|Hello from Porto, where we've walked our feet off.|Sending sunny wishes from the beach in Nice.|Love from Kyoto! We're off to the gardens next.|Hi all from Bergen. The harbour smells of salt.|Warm wishes from our holiday in Malta.
Hello from our little holiday hideaway!|Hope your holiday in Porto is going well. Love, Jo.|I visited Kyoto in April and kept every ticket.|Greetings! We're planning a trip to Malta next summer.
The kitchen clock stopped again.|These batteries fit the small torch.

ingredient_measure
Find recipe ingredient entries that specify a quantity of flour by weight.|Is the flour in an ingredient entry measured by weight?|Flour listed in weight units
225 g plain flour|For the crust — rye flour, 6 oz|Bread flour • 1 kilogram|Sifted rice flour (125 grams)|Ingredients for two loaves — 1 lb wholemeal flour|Pastry mix calls for flour, 0.4 kg
Plain flour, two level cups|Flour as needed, plus 125 g butter|One tablespoon of rice flour|Bake the flour mixture for 25 minutes.
My train has a quiet carriage.|We danced until midnight.

score_draw
Select sports results reporting a match that ended in a draw.|Does the final result show no winner and equal scores?|Full-time tied results
Full time at Pine Park, 2–2.|The clubs split the points in a goalless draw.|Final score, Oaks 13, Comets 13.|Both sides finished level at one apiece.|The match ended with each team on 82.|Neither team broke the deadlock. Final result 0-0.
Half-time score at Pine Park, 2–2.|The teams finished level after extra time but Oaks won on penalties.|The clubs had drawn level before a late winner.|Final score, Oaks 13, Comets 12.
The footpath ends by the mill.|Our last box of pears is ripe.

field_observation
Find field log entries that record a bird species and an exact count of birds seen.|Does this sighting note identify a species and give the number observed?|Birdwatching records with species counts
07:10 East Pond — 4 mallards dabbling.|Barn owl x 1, old silo, dusk.|West hide, 12 June. Three kingfishers seen along the cut.|Eight common swifts circling above Quarry Lane today.|11 am census, reedbed B — 2 grey herons visible.|North shore 16:40, herring gulls counted on sandbar = 19.
07:10 East Pond — several mallards dabbling.|West hide, 12 June. Kingfisher heard only.|Eight unidentified birds circling above Quarry Lane.|We hope to spot three barn owls on today's walk.
The ferry has a new timetable.|The kettle needs descaling.
""",
}


def normalize(text: str) -> str:
    return "".join(c for c in text.casefold() if c.isalnum())


def render() -> list[dict]:
    rows = []
    seen = set()
    ids = set()
    for domain, blocks in GROUPS.items():
        tasks = blocks.strip().split("\n\n")
        if len(tasks) != 10:
            raise ValueError(f"Expected ten tasks in {domain}")
        for block in tasks:
            name, *lines = block.splitlines()
            if not name.isidentifier() or name in ids:
                raise ValueError(f"Invalid or duplicate task name {name!r}")
            ids.add(name)
            row = {"domain": domain, "family_id": f"challenge-{name}", "task_id": name}
            for (key, count), line in zip(FIELDS.items(), lines, strict=True):
                values = [v.strip() for v in line.split("|")]
                if len(values) != count:
                    raise ValueError(
                        f"{name}.{key} needs {count} values, found {len(values)}"
                    )
                for value in values:
                    normalized = normalize(value)
                    if not normalized or normalized in seen:
                        raise ValueError(
                            f"Empty or duplicate {name}.{key} value: {value!r}"
                        )
                    seen.add(normalized)
                row[key] = values
            rows.append(row)
    return rows


def check_overlap(rows: list[dict], paths: list[Path]) -> None:
    index = {normalize(s): r["task_id"] for r in rows for key in FIELDS for s in r[key]}
    for path in paths:
        count = 0
        with path.open(encoding="utf-8") as stream:
            records = (
                json.load(stream)
                if path.suffix == ".json"
                else (json.loads(line) for line in stream if line.strip())
            )
            for row in records:
                if not ("positives" in row and "hard_negatives" in row):
                    raise ValueError(f"Unrecognised row schema in {path}")
                values = [row.get(k, "") for k in ("description", "idea", "canonical")]
                values.extend(row.get("phrasings", {}).values())
                for key in FIELDS:
                    values.extend(row.get(key, []))
                for s in values:
                    match = index.get(normalize(s))
                    if match:
                        raise ValueError(f"Overlap with {path}: {match} matches {s!r}")
                count += 1
        if not count:
            raise ValueError(f"Empty reference dataset {path}")
        print(f"No overlaps in {path} ({count} rows)")


def encode(rows: list[dict]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--against", type=Path, nargs="+", default=[])
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify the existing JSONL without modifying it",
    )
    args = parser.parse_args()
    rows = render()
    check_overlap(rows, args.against)
    output = encode(rows)
    if args.check:
        if OUTPUT.read_text(encoding="utf-8") != output:
            raise SystemExit(f"Outdated artifact {OUTPUT}")
    else:
        OUTPUT.write_text(output, encoding="utf-8")
    print(f"{len(rows)} tasks and {len(rows) * 12} independent texts")


if __name__ == "__main__":
    main()

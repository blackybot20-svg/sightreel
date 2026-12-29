"""Everyday words for sounds, and which of the network's 521 names each one covers."""

import re

# word: names, split by ";". a name that is itself a word here brings its own list
WORDS = {
    "talk": "Speech;Child speech, kid speaking;Conversation;Narration, monologue;Babbling;Whispering;Shout",
    "speech": "Speech;Child speech, kid speaking;Conversation;Narration, monologue;Babbling;Whispering;Shout",
    "speak": "Speech;Child speech, kid speaking;Conversation;Narration, monologue;Babbling;Whispering;Shout",
    "voice": "Speech;Child speech, kid speaking;Conversation;Singing;Shout;Whispering;Humming",
    "cough": "Cough;Throat clearing",
    "snore": "Snoring;Snort;Breathing",
    "shout": "Shout;Yell;Bellow;Whoop;Children shouting;Screaming",
    "sing": "Singing;Choir;Chant;Child singing;Humming;Vocal music;A capella",
    "laugh": "Laughter;Baby laughter;Giggle;Snicker;Belly laugh;Chuckle, chortle",
    "cry": "Crying, sobbing;Baby cry, infant cry;Whimper;Wail, moan",
    "breathe": "Breathing;Gasp;Pant;Sigh;Wheeze;Snoring",
    "drink": "Gurgling;Gargling;Slosh;Burping, eructation;Sniff;Liquid",
    "eat": "Chewing, mastication;Biting;Crunch",
    "blow": "Breathing;Whoosh, swoosh, swish;Wind;Wind noise (microphone);Sigh",
    "clap": "Clapping;Applause;Slap, smack;Finger snapping",
    "applause": "Applause;Clapping;Cheering;Crowd",
    "crowd": "Crowd;Chatter;Hubbub, speech noise, speech babble;Cheering",
    "step": "Walk, footsteps;Run;Shuffle",
    "footstep": "Walk, footsteps;Run;Shuffle",
    "walk": "Walk, footsteps;Shuffle",
    "animal": "Animal;Domestic animals, pets;Livestock, farm animals, working animals;Wild animals;Dog;Bark;Yip;Howl;Bow-wow;Growling;Whimper (dog);Cat;Purr;Meow;Hiss;Caterwaul;Horse;Neigh, whinny;Cattle, bovinae;Moo;Pig;Oink;Goat;Bleat;Sheep;Fowl;Chicken, rooster;Cluck;Crowing, cock-a-doodle-doo;Turkey;Gobble;Duck;Quack;Goose;Honk;Roar;Bird;Bird vocalization, bird call, bird song;Chirp, tweet;Squawk;Pigeon, dove;Coo;Crow;Caw;Owl;Hoot;Insect;Cricket;Mosquito;Fly, housefly;Bee, wasp, etc.;Frog;Croak;Rodents, rats, mice;Mouse;Canidae, dogs, wolves;Whale vocalization",
    "dog": "Dog;Bark;Yip;Howl;Bow-wow;Growling;Whimper (dog)",
    "cat": "Cat;Purr;Meow;Hiss;Caterwaul",
    "cow": "Cattle, bovinae;Moo;Cowbell",
    "chicken": "Chicken, rooster;Cluck;Crowing, cock-a-doodle-doo;Fowl",
    "hen": "Cluck;Chicken, rooster;Fowl",
    "rooster": "Crowing, cock-a-doodle-doo;Chicken, rooster",
    "crow": "Crow;Caw",
    "pig": "Pig;Oink",
    "sheep": "Sheep;Bleat;Goat",
    "goat": "Goat;Bleat;Sheep",
    "horse": "Horse;Clip-clop;Neigh, whinny",
    "duck": "Duck;Quack;Goose",
    "frog": "Frog;Croak",
    "cricket": "Cricket;Insect",
    "bird": "Bird;Bird vocalization, bird call, bird song;Chirp, tweet;Squawk;Pigeon, dove;Coo;Crow;Caw;Owl;Hoot;Bird flight, flapping wings",
    "insect": "Insect;Cricket;Mosquito;Fly, housefly;Buzz;Bee, wasp, etc.",
    "music": "Music;Musical instrument;Song;Background music",
    "bell": "Bell;Church bell;Jingle bell;Bicycle bell;Chime;Doorbell;Ding;Tubular bells",
    "door": "Door;Sliding door;Slam;Squeak;Creak;Cupboard open or close;Knock",
    "open": "Door;Sliding door;Slam;Cupboard open or close;Drawer open or close;Zipper (clothing);Creak;Squeak",
    "drawer": "Drawer open or close;Cupboard open or close;Sliding door",
    "cupboard": "Cupboard open or close;Drawer open or close;Door",
    "zip": "Zipper (clothing)",
    "knock": "Knock;Tap;Thump, thud;Thunk;Door",
    "hit": "Knock;Tap;Thump, thud;Thunk;Bang;Slap, smack;Whack, thwack;Wood;Hammer;Chink, clink;Clang",
    "drop": "Thump, thud;Thunk;Bouncing;Clatter;Coin (dropping);Bang;Smash, crash",
    "fall": "Thump, thud;Thunk;Bouncing;Clatter;Bang;Smash, crash",
    "bounce": "Bouncing;Basketball bounce;Thump, thud",
    "ball": "Bouncing;Basketball bounce;Roll;Thump, thud",
    "roll": "Roll;Rumble;Skateboard;Bouncing;Rattle;Train wheels squealing",
    "slide": "Scrape;Rub;Sliding door;Scratch;Skidding",
    "rub": "Rub;Scrape;Scratch;Sanding;Filing (rasp)",
    "scratch": "Scratch;Scrape;Rub;Writing",
    "saw": "Sawing;Filing (rasp);Sanding;Scrape;Rub",
    "write": "Writing;Scratch;Scrape;Rub",
    "draw": "Writing;Scratch;Scrape;Rub",
    "cut": "Scissors;Chopping (food);Chop;Sawing",
    "break": "Breaking;Shatter;Smash, crash;Crack;Splinter;Crushing;Tearing;Crunch",
    "snap": "Crack;Splinter;Finger snapping;Breaking",
    "tear": "Tearing;Crumpling, crinkling;Rustle",
    "rip": "Tearing;Crumpling, crinkling;Rustle",
    "crumple": "Crumpling, crinkling;Rustle;Tearing;Crushing",
    "paper": "Crumpling, crinkling;Rustle;Tearing;Shuffling cards;Writing",
    "bag": "Crumpling, crinkling;Rustle",
    "rustle": "Rustle;Crumpling, crinkling;Rustling leaves;Flap",
    "cloth": "Rustle;Flap;Rub;Zipper (clothing)",
    "glass": "Glass;Chink, clink;Shatter;Dishes, pots, and pans",
    "dish": "Dishes, pots, and pans;Cutlery, silverware;Chink, clink;Clatter;Glass",
    "cutlery": "Cutlery, silverware;Chink, clink;Dishes, pots, and pans;Jingle, tinkle",
    "metal": "Clang;Cutlery, silverware;Chink, clink;Jingle, tinkle;Clatter;Keys jangling",
    "wood": "Wood;Knock;Chop;Splinter",
    "coin": "Coin (dropping);Jingle, tinkle;Chink, clink;Ping",
    "key": "Keys jangling;Jingle, tinkle",
    "water": "Water;Liquid;Pour;Drip;Trickle, dribble;Gush;Fill (with liquid);Splash, splatter;Slosh;Gurgling;Stream;Water tap, faucet;Sink (filling or washing);Bathtub (filling or washing);Rain;Waterfall;Spray;Stir;Boiling;Toilet flush",
    "liquid": "Liquid;Water;Pour;Drip;Trickle, dribble;Gush;Fill (with liquid);Splash, splatter;Slosh;Gurgling;Stream;Water tap, faucet;Sink (filling or washing);Stir;Spray;Boiling",
    "pour": "Pour;Fill (with liquid);Trickle, dribble;Liquid;Water;Gurgling;Gush",
    "drip": "Drip;Plop;Raindrop;Trickle, dribble",
    "water drop": "Drip;Plop;Raindrop;Water;Tick;Ping",
    "splash": "Splash, splatter;Slosh;Plop;Water",
    "stir": "Stir;Chink, clink;Cutlery, silverware;Slosh",
    "tap water": "Water tap, faucet;Sink (filling or washing)",
    "rain": "Rain;Raindrop;Rain on surface",
    "sea": "Ocean;Waves, surf",
    "wave": "Waves, surf;Ocean",
    "storm": "Thunderstorm;Thunder;Wind;Rain",
    "type": "Typing;Computer keyboard;Typewriter",
    "keyboard": "Computer keyboard;Typing;Typewriter",
    "click": "Clicking;Tick;Tap;Camera;Finger snapping;Ratchet, pawl",
    "mouse click": "Clicking;Tick;Tap;Computer keyboard;Camera",
    "switch": "Clicking;Tick;Ratchet, pawl;Clock",
    "clock": "Clock;Tick;Tick-tock",
    "alarm": "Alarm;Alarm clock;Smoke detector, smoke alarm;Fire alarm;Beep, bleep;Buzzer;Car alarm",
    "beep": "Beep, bleep;Alarm;Buzzer;Ping;Ding;Reversing beeps;Microwave oven",
    "phone": "Telephone;Telephone bell ringing;Ringtone;Telephone dialing, DTMF;Dial tone;Busy signal",
    "horn": "Vehicle horn, car horn, honking;Toot;Air horn, truck horn;Train horn;Foghorn",
    "siren": "Siren;Civil defense siren;Police car (siren);Ambulance (siren);Fire engine, fire truck (siren);Emergency vehicle",
    "car": "Car;Motor vehicle (road);Vehicle;Car passing by;Engine;Accelerating, revving, vroom;Traffic noise, roadway noise",
    "train": "Train;Rail transport;Railroad car, train wagon;Train whistle;Train horn;Clickety-clack;Subway, metro, underground",
    "airplane": "Fixed-wing aircraft, airplane;Aircraft;Jet engine;Aircraft engine;Propeller, airscrew",
    "plane": "Fixed-wing aircraft, airplane;Aircraft;Jet engine;Aircraft engine;Propeller, airscrew",
    "helicopter": "Helicopter;Propeller, airscrew;Aircraft",
    "engine": "Engine;Light engine (high frequency);Medium engine (mid frequency);Heavy engine (low frequency);Idling;Accelerating, revving, vroom;Engine starting;Engine knocking",
    "motor": "Engine;Motor vehicle (road);Motorcycle;Power tool;Mechanical fan;Whir",
    "machine": "Mechanisms;Engine;Sewing machine;Whir;Gears;Pump (liquid);Printer",
    "washing machine": "Mechanisms;Whir;Pump (liquid);Sewing machine;Hum",
    "fan": "Mechanical fan;Air conditioning;Whir;Hair dryer",
    "vacuum": "Vacuum cleaner;Hair dryer",
    "chainsaw": "Chainsaw;Power tool",
    "drill": "Drill;Power tool;Dental drill, dentist's drill",
    "tool": "Tools;Power tool;Drill;Hammer;Sawing;Ratchet, pawl",
    "explosion": "Explosion;Boom;Gunshot, gunfire;Fireworks;Firecracker;Burst, pop;Artillery fire",
    "shot": "Gunshot, gunfire;Machine gun;Cap gun;Fusillade;Artillery fire",
    "firework": "Fireworks;Firecracker;Explosion;Burst, pop",
    "pop": "Burst, pop;Plop;Crack",
    "put": "Thump, thud;Thunk;Tap;Knock;Clatter;Chink, clink",
    "cup": "Dishes, pots, and pans;Chink, clink;Cutlery, silverware;Tap;Knock",
    "nail": "Hammer;Knock;Tap",
    "can": "Hiss;Burst, pop;Crack;Splash, splatter;Spray",
    "fire": "Fire;Crackle",
    "cook": "Frying (food);Sizzle;Boiling;Chopping (food);Dishes, pots, and pans",
    "spray": "Spray;Hiss;Steam;Whoosh, swoosh, swish",
    "whistle": "Whistling;Whistle;Steam whistle",
    "creak": "Creak;Squeak;Squeal;Door",
    "squeak": "Squeak;Creak;Squeal",
    "rattle": "Rattle;Clatter;Jingle, tinkle;Maraca",
    "shake": "Rattle;Maraca;Slosh;Clatter",
    "brush": "Toothbrush;Rub;Scrape;Scratch;Sanding",
    "brush teeth": "Toothbrush;Electric toothbrush;Rub;Scrape;Scratch;Sanding",
    "toilet": "Toilet flush;Water",
    "wind": "Wind;Wind noise (microphone);Rustling leaves",
}
SKIP = set(
    "a an and at being by from in into is of off on onto or other others out person people something someone sound noise "
    "some the their to up with which close closing closed down object thing".split()
)


def stem(w):
    """a word without its ending: clapping, claps, clapped -> clap"""
    w = w.lower()
    for end, back in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", ""), ("e", "")):
        if w.endswith(end) and len(w) - len(end) + len(back) >= 3:
            w = w[: len(w) - len(end)] + back
            break
    if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "ls":
        w = w[:-1]
    return w


def _stems(s):
    return [stem(w) for w in re.findall(r"[A-Za-z]+", s)]


def match(text, labels):
    """the network's names that fit an everyday description. "name=Label+Label" picks them by hand"""
    if "=" in text:
        want = [w.strip().lower() for w in text.split("=", 1)[1].split("+")]
        return [i for i, n in enumerate(labels) if n.lower() in want or n.lower().split(",")[0] in want]
    got, dull = set(), {stem(s) for s in SKIP}
    for part in re.split(r",|/|;|\bor\b|\band\b", text):
        ws = _stems(part)
        use = {w for w in ws if w not in dull} or set(ws)
        if not use:
            continue
        mine = {i for i, n in enumerate(labels) if use <= set(_stems(n))}
        lists = [(len(_stems(k)), k, v) for k, v in WORDS.items() if set(_stems(k)) <= set(ws)]
        most = max((q[0] for q in lists), default=0)  # "washing machine" goes before "machine"
        sets = [{i for i, n in enumerate(labels) if n in v.split(";")} for n_, _, v in lists if n_ == most]
        if sets:
            mine = mine if len(use) > 1 else mine & set.union(*sets)  # a wind chime is no wind
            both = set.intersection(*sets)  # "pouring water": what fits both words
            mine |= both or (set() if mine else set.union(*sets))
        elif not mine:
            mine = {i for i, n in enumerate(labels) if use & set(_stems(n))}
        got |= mine
    return sorted(got)

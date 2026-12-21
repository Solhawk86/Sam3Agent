'''MAS3K 37 类词典。'''

from .base import CategoryEntry, ClosedSetVocabulary, default_palette


MAS3K_PALETTE = default_palette(37)


MAS3K_CATEGORIES: tuple[CategoryEntry, ...] = (
    CategoryEntry(
        0,
        "AngelFish",
        "Deep-bodied, laterally compressed reef fish with bold bands or contrasting colors and a strong cheek spine.",
        ("angelfish", "angel fish", "fish"),
    ),
    CategoryEntry(
        1,
        "BatFish",
        "Tall, spade-shaped or disc-like marine fish with elongated dorsal and anal fins and vertical dark bars.",
        ("batfish", "bat fish", "fish"),
    ),
    CategoryEntry(
        2,
        "Butterflyfish",
        "Small oval reef fish with a thin protruding snout, bright yellow/white/black patterns, and often an eyespot or dark eye band.",
        ("butterflyfish", "butterfly fish", "fish"),
    ),
    CategoryEntry(
        3,
        "ClownFish",
        "Small orange, yellow, or red anemonefish with distinct white vertical bars outlined in black, often near sea anemones.",
        ("clownfish", "clown fish", "anemonefish", "fish"),
    ),
    CategoryEntry(
        4,
        "Conch",
        "Marine gastropod mollusk with a large spiral or flared shell, often resting on sand or reef substrate.",
        ("conch shell", "sea snail", "conch", "shell"),
    ),
    CategoryEntry(
        5,
        "Crab",
        "Ten-legged crustacean with a broad flattened carapace and front pincers (excluding hermit crabs living in spiral shells, which are Pagurian).",
        ("crab", "sea crab"),
    ),
    CategoryEntry(
        6,
        "CrocodileFish",
        "Elongated, flattened bottom-dwelling ambush fish with a broad crocodile-like snout, mottled sandy camouflage, and ridged eyes.",
        ("crocodilefish", "flathead fish", "crocodile fish", "fish"),
    ),
    CategoryEntry(
        7,
        "CuttleFish",
        "Cephalopod with an oval flattened body, undulating side fin skirt, W-shaped pupils, and short clustered tentacles at the front.",
        ("cuttlefish", "cuttle fish"),
    ),
    CategoryEntry(
        8,
        "Dolphin",
        "Streamlined marine mammal with a curved dorsal fin, elongated beak-like snout, and horizontal tail flukes.",
        ("dolphin",),
    ),
    CategoryEntry(
        9,
        "ElectricRay",
        "Flattened cartilaginous ray with a rounded circular disc body, thick muscular tail, and dorsal fins near the tail base.",
        ("electric ray", "torpedo ray", "ray"),
    ),
    CategoryEntry(
        10,
        "Fish",
        (
            "Fallback category for generic or other fish that do NOT belong to any specific fish category "
            "(AngelFish, BatFish, Butterflyfish, ClownFish, CrocodileFish, Flounder, FrogFish, GhostPipeFish, "
            "Grouper, LionFish, MorayEel, PipeFish, Piranha, RatFish, ScorpionFish, Shark, SurgeonFish, TriggerFish). "
            "Use a specific fish category whenever identifiable; use Fish only as fallback."
        ),
        ("fish",),
    ),
    CategoryEntry(
        11,
        "Flounder",
        "Strongly flattened bottom-dwelling flatfish lying on its side with both eyes on the upper camouflaged surface.",
        ("flounder", "flatfish", "fish"),
    ),
    CategoryEntry(
        12,
        "FrogFish",
        "Globular, stocky camouflaged anglerfish with warty or sponge-like skin, upturned mouth, and leg-like pectoral fins.",
        ("frogfish", "anglerfish", "frog fish", "fish"),
    ),
    CategoryEntry(
        13,
        "GhostPipeFish",
        "Slender, ornate pipefish-like fish with a long tubular snout, leafy or ragged fin appendages, often hovering head-down.",
        ("ghost pipefish", "pipefish", "fish"),
    ),
    CategoryEntry(
        14,
        "Grouper",
        "Stout-bodied predatory reef fish with a large mouth, heavy lower jaw, rounded tail fin, and mottled or spotted body.",
        ("grouper", "reef fish", "fish"),
    ),
    CategoryEntry(
        15,
        "JellyFish",
        "Translucent gelatinous marine animal with an umbrella-shaped bell and trailing tentacles or oral arms.",
        ("jellyfish", "jelly fish"),
    ),
    CategoryEntry(
        16,
        "LeafySeaDragon",
        "Seahorse relative with an elongated body covered in elaborate leaf-like camouflage appendages.",
        ("leafy seadragon", "seadragon", "sea dragon"),
    ),
    CategoryEntry(
        17,
        "LionFish",
        "Venomous reef fish with dramatic zebra-like vertical stripes and long, fan-like feathery pectoral and dorsal spines.",
        ("lionfish", "lion fish", "fish"),
    ),
    CategoryEntry(
        18,
        "MantaRay",
        "Large pelagic ray with wide triangular wing-like pectoral fins, forward-projecting cephalic lobes beside the mouth, and a whip-like tail.",
        ("manta ray", "ray"),
    ),
    CategoryEntry(
        19,
        "MorayEel",
        "Long snake-like reef eel with a thick scaleless body, dorsal fin running along the back, and prominent jaws often protruding from crevices.",
        ("moray eel", "eel"),
    ),
    CategoryEntry(
        20,
        "Octopus",
        "Soft-bodied cephalopod with a bulbous head/mantle and eight long flexible arms lined with suckers.",
        ("octopus",),
    ),
    CategoryEntry(
        21,
        "Pagurian",
        "Hermit crab occupying a borrowed spiral mollusk shell, with protruding legs, stalked eyes, and claws.",
        ("hermit crab", "crab"),
    ),
    CategoryEntry(
        22,
        "PipeFish",
        "Very thin, straight, elongated tube-bodied fish with a tiny snout and armored rings along its body (without the ornate leafy fins of GhostPipeFish).",
        ("pipefish", "pipe fish", "fish"),
    ),
    CategoryEntry(
        23,
        "Piranha",
        "Deep-bodied freshwater predatory fish with a blunt snout, prominent underbite jaw, and sharp triangular teeth.",
        ("piranha", "fish"),
    ),
    CategoryEntry(
        24,
        "RatFish",
        "Deep-sea cartilaginous chimaera with a large bulbous head, prominent wing-like pectoral fins, and a long tapering whip-like tail.",
        ("chimaera", "ratfish", "rat fish", "fish"),
    ),
    CategoryEntry(
        25,
        "ScorpionFish",
        "Heavily camouflaged bottom-dwelling fish with a large spiny head, fleshy skin tassels/frills, and venomous dorsal spines.",
        ("scorpionfish", "scorpion fish", "stonefish", "fish"),
    ),
    CategoryEntry(
        26,
        "SeaCucumber",
        "Elongated, leathery cylindrical echinoderm resting on the seabed, often covered with bumps or tube feet.",
        ("sea cucumber",),
    ),
    CategoryEntry(
        27,
        "SeaHorse",
        "Small upright-swimming fish with a horse-like bent head, tubular snout, bony rings, and a curled prehensile tail.",
        ("seahorse", "sea horse"),
    ),
    CategoryEntry(
        28,
        "Seal",
        "Pinniped marine mammal with a streamlined furred body, whiskers, and front/rear flippers (including seals and sea lions).",
        ("seal", "sea lion"),
    ),
    CategoryEntry(
        29,
        "Shark",
        "Streamlined cartilaginous predatory fish with prominent dorsal fin, gill slits on the sides, and asymmetric vertical tail fin.",
        ("shark",),
    ),
    CategoryEntry(
        30,
        "Shrimp",
        "Slender crustacean with a segmented translucent or patterned abdomen, long thin antennae, and delicate walking legs.",
        ("shrimp", "prawn"),
    ),
    CategoryEntry(
        31,
        "Slug",
        "Soft-bodied shell-less marine gastropod (sea slug or nudibranch), often colorful with rhinophores or external gill plumes.",
        ("sea slug", "nudibranch", "slug"),
    ),
    CategoryEntry(
        32,
        "StarFish",
        "Star-shaped echinoderm with a central disc and radiating arms (typically five or more) resting on seabed or reef.",
        ("starfish", "sea star"),
    ),
    CategoryEntry(
        33,
        "Stingaree",
        "Bottom-dwelling stingray with a flattened diamond or oval disc body and a long slender tail, often resting on sand.",
        ("stingray", "ray"),
    ),
    CategoryEntry(
        34,
        "SurgeonFish",
        "Oval, laterally compressed reef fish (tang/surgeonfish) with a steep forehead, small mouth, vibrant blue/yellow/striped body, and a scalpel-like spine near the tail base.",
        ("surgeonfish", "tang fish", "surgeon fish", "fish"),
    ),
    CategoryEntry(
        35,
        "TriggerFish",
        "Oval, laterally compressed reef fish with high-set eyes, a strong small mouth, bold geometric markings, and a prominent dorsal trigger spine.",
        ("triggerfish", "trigger fish", "fish"),
    ),
    CategoryEntry(
        36,
        "Turtle",
        "Marine reptile with a domed patterned shell (carapace) and four paddle-like flippers.",
        ("sea turtle", "turtle"),
    ),
)


MAS3K_VOCABULARY = ClosedSetVocabulary(
    name="mas3k",
    prompt_profile="mas3k",
    entries=MAS3K_CATEGORIES,
    palette=MAS3K_PALETTE,
)

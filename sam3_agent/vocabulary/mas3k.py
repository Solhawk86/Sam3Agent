'''MAS3K 37 类闭集词典定义、规范化与提示词渲染。'''

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


_NORMALIZE_PATTERN = re.compile(r"[\s_]+")


@dataclass(frozen=True)
class CategoryEntry:
    '''
    闭集词典中的单个类别，名称与 Earth2Ocean 类别表保持一致。
    '''

    class_id: int
    name: str
    description: str
    sam3_phrases: tuple[str, ...]


@dataclass(frozen=True)
class ClosedSetVocabulary:
    '''
    封装闭集语义分割所需的类别列表、调色板及规范化查询接口。
    '''

    name: str
    entries: tuple[CategoryEntry, ...]
    palette: tuple[tuple[int, int, int], ...]

    def __post_init__(self) -> None:
        '''校验类别编号连续、名称唯一且每类至少含有一个分割短语。'''

        if not self.entries:
            raise ValueError("Vocabulary must contain at least one category")
        seen: set[str] = set()
        for expected_id, entry in enumerate(self.entries):
            if entry.class_id != expected_id:
                raise ValueError(
                    f"Expected contiguous class_id {expected_id}, got {entry.class_id}"
                )
            if not entry.name.strip():
                raise ValueError(f"Empty category name at class_id={entry.class_id}")
            key = _normalize_key(entry.name)
            if key in seen:
                raise ValueError(f"Duplicate category name: {entry.name!r}")
            seen.add(key)
            if not entry.sam3_phrases or any(not p.strip() for p in entry.sam3_phrases):
                raise ValueError(
                    f"Category {entry.name!r} must provide non-empty sam3_phrases"
                )
        if len(self.palette) < len(self.entries):
            raise ValueError("Vocabulary palette must have at least as many colors as classes")

    @property
    def names(self) -> tuple[str, ...]:
        '''返回按 class_id 排序的规范类别名元组。'''

        return tuple(entry.name for entry in self.entries)

    @property
    def class_index(self) -> dict[str, int]:
        '''返回规范类别名到整数 class_id 的映射。'''

        return {entry.name: entry.class_id for entry in self.entries}

    def by_name(self, name: str) -> CategoryEntry | None:
        '''按规范名或可规范化变体查找对应类别条目。'''

        canonical = self.normalize_category(name)
        if canonical is None:
            return None
        return self.entries[self.class_index[canonical]]

    def normalize_category(self, name: Any) -> str | None:
        '''忽略大小写、空格和下划线，将输入映射到规范类别名；无法映射返回 None。'''

        if not isinstance(name, str) or not name.strip():
            return None
        target = _normalize_key(name)
        for entry in self.entries:
            if _normalize_key(entry.name) == target:
                return entry.name
        return None

    def render_for_prompt(self) -> str:
        '''将词典渲染为紧凑 JSON 文本，供阶段 A 与阶段 B 提示词使用。'''

        payload = [
            {
                "id": entry.class_id,
                "name": entry.name,
                "description": entry.description,
                "suggested_phrases": list(entry.sam3_phrases),
            }
            for entry in self.entries
        ]
        return json.dumps(payload, ensure_ascii=False, indent=2)


def _normalize_key(text: str) -> str:
    '''剥离空白与下划线并转为小写，用于规范类别匹配。'''

    return _NORMALIZE_PATTERN.sub("", text.strip()).lower()


MAS3K_PALETTE: tuple[tuple[int, int, int], ...] = (
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255),
    (0, 255, 255), (128, 0, 0), (0, 128, 0), (0, 0, 128), (128, 128, 0),
    (128, 0, 128), (0, 128, 128), (192, 0, 0), (0, 192, 0), (0, 0, 192),
    (192, 192, 0), (192, 0, 192), (0, 192, 192), (64, 0, 0), (0, 64, 0),
    (0, 0, 64), (64, 64, 0), (64, 0, 64), (0, 64, 64), (255, 128, 0),
    (255, 0, 128), (128, 255, 0), (0, 255, 128), (128, 0, 255), (0, 128, 255),
    (255, 64, 0), (255, 0, 64), (64, 255, 0), (0, 255, 64), (64, 0, 255),
    (0, 64, 255), (255, 192, 0),
)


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
    entries=MAS3K_CATEGORIES,
    palette=MAS3K_PALETTE,
)


def normalize_category(
    name: Any,
    vocabulary: ClosedSetVocabulary | None = None,
) -> str | None:
    '''忽略大小写、空格和下划线，将类别名归一化到词典中的规范名称。'''

    vocab = vocabulary or MAS3K_VOCABULARY
    return vocab.normalize_category(name)


def render_vocabulary_for_prompt(
    vocabulary: ClosedSetVocabulary | None = None,
) -> str:
    '''渲染闭集词典为模型可读的结构化文本。'''

    vocab = vocabulary or MAS3K_VOCABULARY
    return vocab.render_for_prompt()

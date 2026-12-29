'''按 USIS10K 多类标注的原始编号和名称定义七类显著目标。'''

from .base import CategoryEntry, ClosedSetVocabulary, default_palette


USIS10K_VOCABULARY = ClosedSetVocabulary(
    name="usis10k",
    prompt_profile="usis10k",
    entries=(
        CategoryEntry(
            0, "wrecks/ruins",
            "Sunken vessels, vehicles, structures, statues and discarded objects such as "
            "cans or tires. Look for manufactured contours, often corroded or encrusted.",
            ("shipwreck", "underwater statue", "submerged debris"),
        ),
        CategoryEntry(
            1, "fish",
            "Fish and other aquatic vertebrates including sharks, rays, eels, sea turtles "
            "and marine mammals. Look for fins, flippers, a shell or a swimming silhouette.",
            ("fish", "stingray", "sea turtle"),
        ),
        CategoryEntry(
            2, "reefs",
            "Coral colonies and conspicuous marine invertebrates such as anemones, "
            "sponges, sea stars, urchins, crabs and jellyfish. Look for polyps, tentacles, "
            "spines or a distinct living colony on the substrate.",
            ("coral", "sea anemone", "starfish"),
        ),
        CategoryEntry(
            3, "aquatic plants",
            "Distinct underwater vegetation and plant-like growth including seagrass, "
            "seaweed and sea fans with blades, fronds or delicate branching fans.",
            ("seagrass", "seaweed", "sea fan"),
        ),
        CategoryEntry(
            4, "human divers",
            "People in the water, including scuba divers, freedivers, snorkelers and "
            "swimmers. Include worn gear such as masks, air tanks and fins.",
            ("scuba diver", "snorkeler", "swimmer"),
        ),
        CategoryEntry(
            5, "robots",
            "Underwater vehicles, remotely operated robots and distinct working instruments "
            "such as cameras, lights and diver propulsion devices. Look for housings, "
            "lenses, thrusters or mechanical arms.",
            ("underwater robot", "submersible", "underwater camera"),
        ),
        CategoryEntry(
            6, "sea-floor",
            "Salient seabed features such as individual rocks, boulders, ledges or "
            "well-defined patches of sand. Follow the visible outline of the substrate.",
            ("underwater rock", "boulder", "sandy seabed"),
        ),
    ),
    palette=default_palette(7),
)

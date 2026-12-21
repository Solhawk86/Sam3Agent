'''按 Earth2Ocean 的顺序定义 SUIM 前景类，调色板对应原始 RGB 标注。'''

from .base import CategoryEntry, ClosedSetVocabulary


SUIM_VOCABULARY = ClosedSetVocabulary(
    name="suim",
    prompt_profile="suim",
    entries=(
        CategoryEntry(0, "Robots/instruments", "Underwater vehicles, cameras and instruments.",
                      ("underwater robot", "underwater equipment", "submersible")),
        CategoryEntry(1, "Plants/sea-grass", "Marine vegetation including seagrass and algae.",
                      ("seagrass", "seaweed", "underwater plants")),
        CategoryEntry(2, "Fish and vertebrates", "Fish, turtles and other aquatic vertebrates.",
                      ("fish", "sea turtle", "marine animal")),
        CategoryEntry(3, "Human divers", "People underwater including their diving gear.",
                      ("scuba diver", "swimmer", "person")),
        CategoryEntry(4, "Reefs and invertebrates", "Coral reefs and other invertebrates.",
                      ("coral reef", "coral", "marine invertebrate")),
        CategoryEntry(5, "Wrecks/ruins", "Sunken vessels and submerged structures.",
                      ("shipwreck", "underwater ruins")),
        CategoryEntry(6, "Sand/sea-floor (& rocks)", "Exposed seabed including sand and rocks.",
                      ("seafloor", "sand", "rocks")),
    ),
    palette=(
        (255, 0, 0), (0, 255, 0), (255, 255, 0), (0, 0, 255),
        (255, 0, 255), (0, 255, 255), (255, 255, 255),
    ),
)

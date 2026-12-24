"""
Collect MIDIs of famous songs to learn basslines from. They come from the "Clean MIDI" part of the
Lakh MIDI dataset (https://colinraffel.com/projects/lmd/), which is sorted by act and title.
"""
import argparse
import hashlib
import re
import tarfile
import urllib.request
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = "http://hog.ee.columbia.edu/craffel/lmd/clean_midi.tar.gz"
SHA256 = "de1bb64cbc0cf35545a05b5c3e786aa6890cfa144edffc4b827ff41bf8c33dc5"
VERSIONS = 2  # of each song, the biggest files first. Some can't be used, and prepare.py counts them as one song

# Spelled the way the dataset spells them. Add or remove acts here.
ACTS = """
2 Unlimited | a-ha | Aaliyah | ABBA | Ace of Base | Al Green | Alanis Morissette | All Saints | Anastacia | Annie Lennox | Aqua
Aretha Franklin | Backstreet Boys | Bananarama | Bee Gees | Bill Withers | Billy Idol | Black Box | Blondie | Bobby Brown
Boney M. | BOWIE DAVID | Boyz II Men | Boyzone | Brandy | Britney Spears | C+C Music Factory | Celine Dion | Chaka Khan | Cher
Chic | Christina Aguilera | Collins Phil | Commodores | Coolio | Corona | Crow Sheryl | Culture Beat | Culture Club
Cyndi Lauper | Daft Punk | Darude | David Bowie | Depeche Mode | Des'ree | Destiny's Child | Diana Ross | Donna Summer
Dr. Alban | Dr. Dre | Duran Duran | Earth, Wind & Fire | Eiffel 65 | Elton John | Eminem | En Vogue | Enrique Iglesias | Erasure
Estefan Gloria | Eurythmics | Faithless | Fatboy Slim | Fleetwood Mac | Four Tops | Frankie Goes to Hollywood | Fugees
Gaye,Marvin | Genesis | George Michael | Gloria Estefan | Gloria Gaynor | Haddaway | Hall & Oates | Hanson | Hot Chocolate
Huey Lewis & The News | Inner Circle | INXS | Irene Cara | Jackson 5 | Jackson Michael | Jamiroquai | Janet Jackson
Jennifer Lopez | John Elton | Kate Bush | KC and The Sunshine Band | Kenny Loggins | Kim Wilde | Kool & The Gang | Kylie Minogue
La Bouche | Laura Branigan | Lenny Kravitz | Level 42 | Lionel Richie | Lisa Stansfield | Los Del Rio | Lou Bega | M People
Madonna | Mariah Carey | Marvin Gaye | MC Hammer | Michael George | Michael Jackson | Moby | Monica | Mr. Mister
Natalie Imbruglia | New Order | No Doubt | Paula Abdul | Pet Shop Boys | Peter Gabriel | Phil Collins | Prince | Queen
Randy Crawford | Real McCoy | RICHIE LIONEL | Rick Astley | Ricky Martin | Right Said Fred | Robbie Williams | Robert Miles
Robert Palmer | Ronan Keating | Ross | Roxette | Sade | Salt-N-Pepa | Savage Garden | Seal | Shaggy | Sheryl Crow | Simple Minds
Simply Red | Sister Sledge | Snap | Soft Cell | Spandau Ballet | Spice Girls | Stansfield Lisa | Stevie Wonder | Sting
Summer Donna | Take That | Talking Heads | Tears for Fears | Technotronic | Texas | The Bangles | The Beatles | The Cardigans
The Cars | The Corrs | The Cranberries | The Cure | The Human League | The Isley Brothers | The Notorious B.I.G.
The Pointer Sisters | The Police | The Prodigy | The Supremes | The Temptations | The Weather Girls | Tina Turner | TLC
Toni Braxton | Toto | Tupac | TURNER TINA | U2 | UB40 | Ultravox | Usher | Vanilla Ice | Vengaboys | Village People | Westlife
Wham! | Whigfield | Whitney Houston | Will Smith | Wonder Stevie | Yazoo
"""


def download(to: Path):
    print(f"Downloading {ARCHIVE} (223 MB)")
    to.parent.mkdir(parents=True, exist_ok=True)
    partial = to.with_suffix(".partial")
    urllib.request.urlretrieve(ARCHIVE, partial)
    with open(partial, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise SystemExit(f"{partial} isn't the file this script was written for, so it wasn't used.")
    partial.rename(to)


def unpack(archive: Path, out: Path, acts) -> int:
    """Write the chosen acts' songs into one folder, as "act - title~version.mid". Returns how many songs there are."""
    acts, songs = {a.lower() for a in acts}, defaultdict(list)
    with tarfile.open(archive) as tar:
        for file in tar:
            parts = file.name.split("/")
            if file.isfile() and len(parts) == 3 and parts[1].lower() in acts and parts[2].lower().endswith(".mid") and 5_000 < file.size < 400_000:
                title = re.sub(r"(\.\d+)?\.mid$", "", parts[2].lower())  # "Beat It.2.mid" is another version of "Beat It.mid"
                songs[parts[1], re.sub(r"\(.*?\)|[^a-z0-9]", "", title)].append(file)
        out.mkdir(parents=True, exist_ok=True)
        chosen = {}
        for (act, title), files in songs.items():
            for i, file in enumerate(sorted(files, key=lambda f: -f.size)[:VERSIONS]):
                chosen[file.name] = re.sub(r"[^\w &'.,!-]", "_", f"{act} - {title}")[:90] + f"~{i}.mid"
        for file in tar:
            if file.name in chosen:
                data = tar.extractfile(file).read()
                if data[:4] == b"MThd":
                    (out / chosen[file.name]).write_bytes(data)
    return len(songs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect famous songs to learn basslines from", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--archive", default=str(PROJECT_ROOT / "data" / "clean_midi.tar.gz"), help="Downloaded if it isn't there yet")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "data" / "pop_midi"))
    args = parser.parse_args()
    archive, out = Path(args.archive).expanduser(), Path(args.out).expanduser()
    if not archive.exists():
        download(archive)
    acts = [a.strip() for a in ACTS.replace("\n", "|").split("|") if a.strip()]
    print(f"{unpack(archive, out, acts)} songs by {len(acts)} acts are in {out}")
    print(f"Next: python scripts/prepare.py --pop --others_of data/loops.jsonl.gz --out data/pop.jsonl.gz --data_path {out}")

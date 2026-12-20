// RL environment over the core; see include/env/Env.h and docs/env.md.
#include "env/Env.h"

#include <algorithm>
#include <cstring>
#include <array>
#include <iterator>
#include <random>

#include "constants/CardFacts.h"
#include "constants/MonsterIntents.h"
#include "sim/search/Action.h"

using namespace sts;
using namespace sts::env;

int sts::env::shownRelicCounter(const RelicInstance &r, bool inBattle, const BattleContext &bc, const GameContext &gc) {
    const auto &p = bc.player;
    switch (r.id) {
        case RelicId::HAPPY_FLOWER: return inBattle ? p.happyFlowerCounter : r.data;
        case RelicId::INCENSE_BURNER: return inBattle ? p.incenseBurnerCounter : r.data;
        case RelicId::INK_BOTTLE: return inBattle ? p.inkBottleCounter : r.data;
        case RelicId::INSERTER: return inBattle ? p.inserterCounter : r.data;
        case RelicId::NUNCHAKU: return inBattle ? p.nunchakuCounter : r.data;
        case RelicId::SUNDIAL: return inBattle ? p.sundialCounter : r.data;
        case RelicId::PEN_NIB: return inBattle ? (p.penNibCounter == -1 ? 9 : p.penNibCounter) : r.data;
        case RelicId::KUNAI:
        case RelicId::SHURIKEN:
        case RelicId::ORNAMENTAL_FAN: return inBattle ? p.attacksPlayedThisTurn % 3 : -1;
        case RelicId::LETTER_OPENER: return inBattle ? p.skillsPlayedThisTurn % 3 : -1;
        case RelicId::VELVET_CHOKER: return inBattle ? std::min<int>(p.cardsPlayedThisTurn, 6) : -1;
        case RelicId::CAPTAINS_WHEEL: return inBattle && bc.turn + 1 < 3 ? bc.turn + 1 : -1;
        case RelicId::HORN_CLEAT: return inBattle && bc.turn + 1 < 2 ? bc.turn + 1 : -1;
        case RelicId::STONE_CALENDAR: return inBattle ? bc.turn + 1 : -1;
        case RelicId::POCKETWATCH: return inBattle ? p.cardsPlayedThisTurn : -1;
        case RelicId::DU_VU_DOLL: {
            int curses = 0;
            for (const auto &c : gc.deck.cards) curses += c.getType() == CardType::CURSE;
            return curses;
        }
        case RelicId::NEOWS_LAMENT: {
            const int left = inBattle ? r.data - 1 : r.data;
            return left > 0 ? left : -1;
        }
        case RelicId::OMAMORI: {
            const bool implant = inBattle && bc.monsters.arr[0].id == MonsterId::WRITHING_MASS && bc.monsters.arr[0].miscInfo;
            return std::max(r.data - (implant ? 1 : 0), 0);
        }
        case RelicId::MATRYOSHKA:
        case RelicId::WING_BOOTS:
        case RelicId::NLOTHS_HUNGRY_FACE: return r.data > 0 ? r.data : -1;
        case RelicId::TINY_CHEST:
        case RelicId::GIRYA: return r.data;
        default: return -1;
    }
}

namespace {

using RT = search::GameAction::RewardsActionType;

constexpr int SHOP_REMOVE = 13, SHOP_LEAVE = 14;

float id1(int v) { return static_cast<float>(v + 1); }

bool matchFaceDown(const GameContext &gc, int p) {   // as isValidMatchAndKeepEventAction
    const auto &cards = gc.info.toSelectCards;
    return p >= 0 && p < cards.size() && cards[p].card.id != CardId::INVALID && cards[p].deckIdx != 0;
}

bool isMultiTask(CardSelectTask t) {
    return t == CardSelectTask::EXHAUST_MANY || t == CardSelectTask::GAMBLE || t == CardSelectTask::DISCARD ||
           t == CardSelectTask::RETAIN || t == CardSelectTask::SCRY || t == CardSelectTask::MEDITATE ||
           t == CardSelectTask::FORETHOUGHT_MANY;
}

// multi select pick range: Scry = the scried grid (0 = draw pile top), Meditate = the discard pile, else the hand
int multiRange(const BattleContext &bc) {
    switch (bc.cardSelectInfo.cardSelectTask) {
        case CardSelectTask::SCRY: return bc.cardSelectInfo.data0;
        case CardSelectTask::MEDITATE: return static_cast<int>(bc.cards.discardPile.size());
        default: return bc.cards.cardsInHand;
    }
}

void putCard(float *p, CardId id, bool upgraded) {
    p[0] = id1(static_cast<int>(id));
    p[1] = upgraded ? 1.0f : 0.0f;
}

int publicMonsterMisc(const Monster &m) {
    // Louse and Darkling store their hidden spawn-rolled attack damage in miscInfo before attacking.
    if (m.id == MonsterId::GREEN_LOUSE || m.id == MonsterId::RED_LOUSE || m.id == MonsterId::DARKLING) {
        return 0;
    }
    return m.miscInfo;
}

std::uint64_t fnvMix(std::uint64_t h, std::uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
    return h;
}

// Advertised amounts and offered items, without reading hidden outcomes.
void putEventOffer(float *q, const GameContext &gc, int option) {
    const auto &info = gc.info;
    const bool unfavorable = gc.ascension >= 15;
    float &gold = q[CHOICE_EVENT], &hp = q[CHOICE_EVENT + 1], &maxHp = q[CHOICE_EVENT + 2];
    float *card = q + CHOICE_EVENT + 3;
    float &potion = q[CHOICE_EVENT + 5], &relic = q[CHOICE_EVENT + 6];
    const auto giveCard = [&](int index) {
        if (index >= 0 && index < gc.deck.size()) {
            const auto &c = gc.deck.cards[index];
            putCard(card, c.id, c.upgraded);
            q[4] = static_cast<float>(c.misc);
        }
    };
    switch (gc.curEvent) {
        case Event::WE_MEET_AGAIN:
            if (option == 0) potion = id1(static_cast<int>(gc.potions[info.potionIdx]));
            if (option == 1) gold = -info.gold;
            if (option == 2) giveCard(info.cardIdx);
            break;
        case Event::FALLING:
            if (option < 3) {
                const int cards[] = {info.skillCardDeckIdx, info.powerCardDeckIdx, info.attackCardDeckIdx};
                giveCard(cards[option]);
            }
            break;
        case Event::NLOTH:
            if (option < 2) {
                const int index = option == 0 ? info.relicIdx0 : info.relicIdx1;
                relic = id1(static_cast<int>(gc.relics.relics[index].id));
            }
            break;
        case Event::FORGOTTEN_ALTAR:
            if (option == 0) relic = id1(static_cast<int>(RelicId::GOLDEN_IDOL));
            if (option == 1) { hp = -info.hpAmount0; maxHp = 5; }
            break;
        case Event::THE_MOAI_HEAD:
            if (option == 0) maxHp = -info.hpAmount0;
            if (option == 1) { gold = 333; relic = id1(static_cast<int>(RelicId::GOLDEN_IDOL)); }
            break;
        case Event::VAMPIRES:
            if (option == 0) maxHp = -info.hpAmount0;
            if (option == 1) relic = id1(static_cast<int>(RelicId::BLOOD_VIAL));
            break;
        case Event::GHOSTS:
            if (option == 0) maxHp = -info.hpAmount0;
            break;
        case Event::GOLDEN_IDOL:
            if (option == 3) hp = -info.hpAmount0;
            if (option == 4) maxHp = -info.hpAmount1;
            break;
        case Event::GOLDEN_SHRINE:
            if (option == 0) gold = unfavorable ? 50 : 100;
            if (option == 1) gold = 275;
            break;
        case Event::PLEADING_VAGRANT:
            if (option == 0) gold = -85;
            break;
        case Event::OLD_BEGGAR:
            if (option == 0) gold = -75;
            break;
        case Event::MASKED_BANDITS:
            if (option == 0) gold = -gc.gold;
            break;
        case Event::TOMB_OF_LORD_RED_MASK:
            if (option == 0) gold = 222;
            if (option == 1) gold = -gc.gold;
            break;
        case Event::CURSED_TOME:
            if (option >= 2 && option <= 4) hp = -(option - 1);
            if (option == 5) hp = unfavorable ? -15 : -10;
            if (option == 6) hp = -3;
            break;
        case Event::WING_STATUE:
            if (option == 0) hp = -7;
            break;
        case Event::THE_SSSSSERPENT:
            if (option == 0) gold = unfavorable ? 150 : 175;
            break;
        case Event::THE_NEST:
            if (option == 0) gold = unfavorable ? 50 : 99;
            if (option == 1) hp = -6;
            break;
        case Event::MINDBLOOM:
            if (option == 2) gold = 999;
            break;
        case Event::DESIGNER_IN_SPIRE:
            if (option < 5) {
                const int prices[] = {unfavorable ? 50 : 40, unfavorable ? 50 : 40,
                                      unfavorable ? 75 : 60, unfavorable ? 75 : 60, unfavorable ? 110 : 90};
                gold = -prices[option];
            } else if (option == 5) {
                hp = unfavorable ? -5 : -3;
            }
            break;
        case Event::KNOWING_SKULL: {
            const int costs[] = {info.hpAmount0, info.hpAmount1, info.hpAmount2, 6};
            if (option < 4) hp = -costs[option];
            if (option == 1) gold = 90;
            break;
        }
        case Event::FACE_TRADER:
            if (option == 0) { hp = -info.hpAmount0; gold = unfavorable ? 50 : 75; }
            break;
        case Event::THE_CLERIC:
            if (option == 0) { gold = -35; hp = info.hpAmount0; }
            if (option == 1) gold = unfavorable ? -75 : -50;
            break;
        case Event::THE_WOMAN_IN_BLUE:
            if (option < 3) gold = -(20 + 10 * option);
            if (option == 3 && unfavorable) hp = -info.hpAmount0;
            break;
        case Event::THE_JOUST:
            gold = -50;
            break;
        case Event::THE_LIBRARY:
            if (option == 1) hp = info.hpAmount0;
            break;
        case Event::SHINING_LIGHT:
            if (option == 0) hp = -info.hpAmount0;
            break;
        case Event::SCRAP_OOZE:
            if (option == 0) hp = -((unfavorable ? 5 : 3) + info.eventData);
            break;
        case Event::SENSORY_STONE:
            hp = -5 * option;
            break;
        case Event::WINDING_HALLS:
            if (option == 0) hp = -info.hpAmount0;
            if (option == 1) hp = info.hpAmount1;
            if (option == 2) maxHp = -info.hpAmount2;
            break;
        case Event::WORLD_OF_GOOP:
            if (option == 0) { gold = 75; hp = -11; }
            if (option == 1) gold = -info.goldLoss;
            break;
        default:
            break;
    }
}

}  // namespace

namespace {
    constexpr std::uint64_t START_SALT = 0x5bd1e9955bd1e995ULL;
    double startDraw(std::mt19937_64 &rng) { return static_cast<double>(rng() >> 11) * 0x1p-53; }
}

bool Env::randomStartThin(std::uint64_t seed, double share, double thinShare) {
    if (thinShare <= 0) return false;
    std::mt19937_64 rng(seed ^ START_SALT);
    const double u = startDraw(rng);
    return u >= share && u < share + thinShare;
}

std::vector<CardId> Env::randomStartCards(std::uint64_t seed, CharacterClass character, double share, int maxCards) {
    if (share <= 0 || maxCards <= 0) return {};
    static const auto pools = [] {   // [class][common, uncommon, rare, any of them]
        std::array<std::array<std::vector<CardId>, 4>, 4> p;
        for (int i = 1; i < static_cast<int>(std::size(cardEnumStrings)); ++i) {
            const auto id = static_cast<CardId>(i);
            const auto color = static_cast<int>(getCardColor(id));
            const auto rarity = getCardRarity(id);
            if (color < 4 && (rarity == CardRarity::COMMON || rarity == CardRarity::UNCOMMON || rarity == CardRarity::RARE)) {
                p[color][static_cast<int>(rarity)].push_back(id);
                p[color][3].push_back(id);
            }
        }
        return p;
    }();
    std::mt19937_64 rng(seed ^ START_SALT);
    if (startDraw(rng) >= share) return {};
    const auto &pool = pools[static_cast<int>(character)];   // CharacterClass and CardColor share their first four values
    const auto pick = [&](CardRarity r) {
        const auto &cards = pool[static_cast<int>(r)];
        return cards[rng() % cards.size()];
    };
    std::vector<CardId> out{pick(CardRarity::RARE), pick(CardRarity::UNCOMMON), pick(CardRarity::UNCOMMON)};
    for (int extra = static_cast<int>(rng() % (std::max(maxCards, 3) - 2)); extra > 0; --extra) {
        out.push_back(pool[3][rng() % pool[3].size()]);
    }
    return out;
}

Env::StartCurriculumSample Env::sampleStartCurriculum(std::uint64_t seed, CharacterClass character,
                                                      double startShare, int startMax,
                                                      double thinShare, double synergyStartShare) {
    StartCurriculumSample out;
    if (startShare <= 0.0 && thinShare <= 0.0 && synergyStartShare <= 0.0) return out;
    std::mt19937_64 rng(seed ^ START_SALT);
    const double u = startDraw(rng);
    if (startShare > 0.0 && startMax > 0 && u < startShare) {
        out.cards = randomStartCards(seed, character, startShare, startMax);
        out.kind = out.cards.empty() ? 0 : 1;
        return out;
    }
    if (thinShare > 0.0 && u >= startShare && u < startShare + thinShare) {
        out.thin = true;
        out.kind = 2;
        return out;
    }
    if (synergyStartShare > 0.0 && u >= startShare + thinShare && u < startShare + thinShare + synergyStartShare) {
        const bool isPair = startDraw(rng) < 0.60;
        out.kind = isPair ? 4 : 3;
        if (character == CharacterClass::IRONCLAD) {
            if (isPair) {
                static constexpr std::array<std::array<CardId, 2>, 10> kPairs = {{
                    {CardId::CORRUPTION, CardId::FEEL_NO_PAIN},
                    {CardId::CORRUPTION, CardId::DARK_EMBRACE},
                    {CardId::DARK_EMBRACE, CardId::BURNING_PACT},
                    {CardId::DARK_EMBRACE, CardId::TRUE_GRIT},
                    {CardId::FEEL_NO_PAIN, CardId::SECOND_WIND},
                    {CardId::POWER_THROUGH, CardId::EVOLVE},
                    {CardId::POWER_THROUGH, CardId::SECOND_WIND},
                    {CardId::EVOLVE, CardId::RECKLESS_CHARGE},
                    {CardId::BARRICADE, CardId::ENTRENCH},
                    {CardId::BARRICADE, CardId::BODY_SLAM},
                }};
                const auto &pair = kPairs[rng() % kPairs.size()];
                out.cards.assign(pair.begin(), pair.end());
            } else {
                static constexpr std::array<CardId, 7> kSingles = {
                    CardId::DARK_EMBRACE,
                    CardId::FEEL_NO_PAIN,
                    CardId::CORRUPTION,
                    CardId::EVOLVE,
                    CardId::BURNING_PACT,
                    CardId::SECOND_WIND,
                    CardId::BARRICADE,
                };
                out.cards.push_back(kSingles[rng() % kSingles.size()]);
            }
        } else if (character == CharacterClass::SILENT) {
            static constexpr std::array<std::array<CardId, 2>, 3> kPairs = {{
                {CardId::ACROBATICS, CardId::REFLEX},
                {CardId::CALCULATED_GAMBLE, CardId::TACTICIAN},
                {CardId::NOXIOUS_FUMES, CardId::CATALYST},
            }};
            const auto &pair = kPairs[rng() % kPairs.size()];
            if (isPair) out.cards.assign(pair.begin(), pair.end());
            else out.cards.push_back(pair[0]);
        } else if (character == CharacterClass::DEFECT) {
            static constexpr std::array<std::array<CardId, 2>, 3> kPairs = {{
                {CardId::DEFRAGMENT, CardId::GLACIER},
                {CardId::BIASED_COGNITION, CardId::CORE_SURGE},
                {CardId::ECHO_FORM, CardId::SELF_REPAIR},
            }};
            const auto &pair = kPairs[rng() % kPairs.size()];
            if (isPair) out.cards.assign(pair.begin(), pair.end());
            else out.cards.push_back(pair[0]);
        } else {
            static constexpr std::array<std::array<CardId, 2>, 3> kPairs = {{
                {CardId::RUSHDOWN, CardId::INNER_PEACE},
                {CardId::MENTAL_FORTRESS, CardId::TANTRUM},
                {CardId::TALK_TO_THE_HAND, CardId::FLURRY_OF_BLOWS},
            }};
            const auto &pair = kPairs[rng() % kPairs.size()];
            if (isPair) out.cards.assign(pair.begin(), pair.end());
            else out.cards.push_back(pair[0]);
        }
        return out;
    }
    return out;
}

void Env::reset(std::uint64_t seed, int ascension, bool finalActAvailable, CharacterClass character,
                const std::vector<CardId> &startCards, bool startThin, std::uint8_t startCurriculum) {
    practice = false;
    practiceSynthetic = false;
    practiceChainSecondBoss = false;
    practiceSource = 0;
    practiceSynergyGroup = -1;
    practiceSeed = 0;
    practiceAct4Chain = false;
    practiceAct4ReachedHeart = false;
    practiceShieldHpLoss = 0;
    practiceHeartEntryHp = 0;
    practiceHeartEntryPotions = 0;
    stalled = false;
    resetCombatGuards();
    combatStart.reset();
    gc = GameContext(character, seed, ascension);
    gc.setFinalActAvailable(finalActAvailable);
    for (const auto id : startCards) gc.deck.obtainRaw(Card(id));
    if (startThin) {
        int strikes = 2, defends = 2;
        for (int i = static_cast<int>(gc.deck.cards.size()) - 1; i >= 0; --i) {
            const auto id = gc.deck.cards[i].getId();
            if ((id == CardId::STRIKE_RED || id == CardId::STRIKE_GREEN || id == CardId::STRIKE_BLUE || id == CardId::STRIKE_PURPLE) && strikes > 0) {
                --strikes;
                gc.deck.remove(gc, i);
            } else if ((id == CardId::DEFEND_RED || id == CardId::DEFEND_GREEN || id == CardId::DEFEND_BLUE || id == CardId::DEFEND_PURPLE) && defends > 0) {
                --defends;
                gc.deck.remove(gc, i);
            }
        }
    }
    bc = BattleContext();
    inBattle = false;
    steps = 0;
    multiSel.clear();
    matchFirst = -1;
    matchSeen.fill(CardId::INVALID);
    episode = Episode();
    episode.seed = seed;
    episode.ascension = ascension;
    episode.finalAct = finalActAvailable;
    episode.character = character;
    episode.startCards = startCards;
    episode.startThin = startThin;
    episode.startCurriculum = startCurriculum;
    lastDeck = gc.deck.cards;
    lastRelics.clear();
    for (const auto &r : gc.relics.relics) lastRelics.push_back(r.id);
    pendingSource = Source::OTHER;
    pendingEvent = Event::INVALID;
    lastFloor = gc.floorNum;
    afterGameStep();
}

void Env::reseed(std::uint64_t newSeed) {
    // Determinize all hidden future RNG streams and pre-shuffled pools from newSeed,
    // keeping all player-visible state (map, current boss, deck, relics, current screen/offers) untouched.
    gc.seed = newSeed;
    gc.neowRng = Random(newSeed);
    gc.treasureRng = Random(newSeed);
    gc.eventRng = Random(newSeed);
    gc.relicRng = Random(newSeed);
    gc.potionRng = Random(newSeed);
    gc.cardRng = Random(newSeed);
    gc.cardRandomRng = Random(newSeed);
    gc.merchantRng = Random(newSeed);
    gc.monsterRng = Random(newSeed);
    gc.shuffleRng = Random(newSeed);
    gc.miscRng = Random(newSeed);
    gc.aiRng = Random(newSeed);
    gc.monsterHpRng = Random(newSeed);
    gc.mathUtilRng = Random(newSeed ^ 0x5EED5EED5EED5EEDULL);
    gc.collectionsRng = java::Random(newSeed ^ 0x0C011EC7105ULL);

    // Shuffle remaining unseen relic pools (preserving exact remaining set).
    java::Collections::shuffle(gc.commonRelicPool.begin(), gc.commonRelicPool.end(),
                               java::Random(gc.relicRng.nextLong()));
    java::Collections::shuffle(gc.uncommonRelicPool.begin(), gc.uncommonRelicPool.end(),
                               java::Random(gc.relicRng.nextLong()));
    java::Collections::shuffle(gc.rareRelicPool.begin(), gc.rareRelicPool.end(),
                               java::Random(gc.relicRng.nextLong()));
    java::Collections::shuffle(gc.shopRelicPool.begin(), gc.shopRelicPool.end(),
                               java::Random(gc.relicRng.nextLong()));
    java::Collections::shuffle(gc.bossRelicPool.begin(), gc.bossRelicPool.end(),
                               java::Random(gc.relicRng.nextLong()));

    // Regenerate unconsumed upcoming monster / elite encounter lists for Acts 1-3,
    // preserving already-fought prefixes so no-repeat rules remain intact and keeping visible gc.boss unchanged.
    if (gc.act >= 1 && gc.act <= 3) {
        const int actIdx = gc.act - 1;
        const int weakLimit = (gc.act == 1) ? 3 : 2;
        const int mOff = std::clamp(gc.monsterListOffset, 0, gc.monsterList.size());
        while (gc.monsterList.size() > mOff) gc.monsterList.pop_back();
        if (mOff < weakLimit) {
            gc.populateMonsterList(
                MonsterEncounterPool::weakEnemies[actIdx],
                MonsterEncounterPool::weakWeights[actIdx],
                MonsterEncounterPool::weakCount[actIdx],
                weakLimit - mOff);
        }
        if (mOff <= weakLimit) {
            gc.populateFirstStrongEnemy(
                MonsterEncounterPool::strongEnemies[actIdx],
                MonsterEncounterPool::strongWeights[actIdx],
                MonsterEncounterPool::strongCount[actIdx]);
            gc.populateMonsterList(
                MonsterEncounterPool::strongEnemies[actIdx],
                MonsterEncounterPool::strongWeights[actIdx],
                MonsterEncounterPool::strongCount[actIdx],
                12);
        } else {
            const int target = weakLimit + 1 + 12;
            const int need = std::max(0, target - mOff);
            if (need > 0) {
                gc.populateMonsterList(
                    MonsterEncounterPool::strongEnemies[actIdx],
                    MonsterEncounterPool::strongWeights[actIdx],
                    MonsterEncounterPool::strongCount[actIdx],
                    need);
            }
        }

        const int eOff = std::clamp(gc.eliteMonsterListOffset, 0, gc.eliteMonsterList.size());
        while (gc.eliteMonsterList.size() > eOff) gc.eliteMonsterList.pop_back();
        while (gc.eliteMonsterList.size() < 10) {
            const float roll = gc.monsterRng.random();
            const int eIdx = roll < (1.0f / 3.0f) ? 0 : (roll < (2.0f / 3.0f) ? 1 : 2);
            const auto toAdd = MonsterEncounterPool::elites[actIdx][eIdx];
            if (gc.eliteMonsterList.empty() || toAdd != gc.eliteMonsterList.back()) {
                gc.eliteMonsterList.push_back(toAdd);
            }
        }

        // Act 3 A20 secondBoss is hidden until the first boss is defeated (floor 50 -> 51).
        if (gc.act == 3 && gc.ascension >= 20 && gc.floorNum < 51) {
            static constexpr MonsterEncounter act3Bosses[3] = {
                MonsterEncounter::AWAKENED_ONE,
                MonsterEncounter::TIME_EATER,
                MonsterEncounter::DONU_AND_DECA,
            };
            MonsterEncounter others[2];
            int k = 0;
            for (auto b : act3Bosses) {
                if (b != gc.boss && k < 2) others[k++] = b;
            }
            if (k == 2) {
                gc.secondBoss = others[gc.monsterRng.randomBoolean() ? 1 : 0];
            }
        }
    }

    // If called mid-combat, also determinize combat RNG streams and hidden draw pile order.
    if (inBattle) {
        bc.seed = newSeed;
        bc.aiRng = Random(newSeed);
        bc.cardRandomRng = Random(newSeed);
        bc.miscRng = Random(newSeed);
        bc.monsterHpRng = Random(newSeed);
        bc.potionRng = Random(newSeed);
        bc.shuffleRng = Random(newSeed);
        bc.cardRng = Random(newSeed);
        bc.collectionsRng = java::Random(newSeed ^ 0x0C011EC7105ULL);
        if (!gc.hasRelic(RelicId::FROZEN_EYE) && bc.cards.drawPile.size() > 1) {
            java::Collections::shuffle(bc.cards.drawPile.begin(), bc.cards.drawPile.end(),
                                       java::Random(bc.shuffleRng.nextLong()));
        }
    }
}

bool Env::resetPractice(const GameContext &snapshot, std::uint64_t seed, bool synthetic, std::uint8_t source,
                        bool chainSecondBoss, std::int8_t synergyGroup) {
    gc = snapshot;
    bc = BattleContext();
    bc.init(gc, gc.info.encounter, &seed);
    if (bc.outcome != Outcome::UNDECIDED) return false;
    inBattle = true;
    practice = true;
    practiceSynthetic = synthetic;
    practiceChainSecondBoss = chainSecondBoss;
    practiceSource = source;
    practiceSynergyGroup = synergyGroup;
    practiceSeed = seed;
    stalled = false;
    practiceStartHp = snapshot.curHp;
    practiceAct4Chain = chainSecondBoss && gc.act == 4 && gc.curRoom == Room::ELITE
                        && gc.info.encounter == MonsterEncounter::SHIELD_AND_SPEAR;
    practiceAct4ReachedHeart = false;
    practiceShieldHpLoss = 0;
    practiceHeartEntryHp = (gc.act == 4 && gc.curRoom == Room::BOSS) ? gc.curHp : 0;
    practiceHeartEntryPotions = (gc.act == 4 && gc.curRoom == Room::BOSS) ? gc.potionCount : 0;
    steps = 0;
    multiSel.clear();
    qualityTurn = -1;
    resetCombatGuards();
    updateCombatGuards();
    episode = Episode();
    episode.seed = seed;
    episode.character = gc.cc;
    episode.ascension = gc.ascension;
    return true;
}

void Env::resetCombatGuards() {
    loopSeen.clear();
    loopTurn = -1;
    loopCutTriggered = false;
    stallTurn = -1;
    stallRun = 0;
    stallMinHp = 0;
    stallAlive.fill(false);
    stallMaxHp.fill(0);
}

void Env::updateCombatGuards() {
    if (!inBattle || bc.outcome != Outcome::UNDECIDED) {
        loopCutTriggered = false;
        return;
    }
    if (bc.inputState != InputState::PLAYER_NORMAL) {
        loopCutTriggered = false;
        return;
    }
    if (stallTurns > 0 && bc.turn != stallTurn) {
        int totalHp = 0;
        std::array<bool, 5> nowAlive{};
        std::array<int, 5> nowMaxHp{};
        for (int i = 0; i < bc.monsters.monsterCount && i < 5; ++i) {
            const auto &m = bc.monsters.arr[i];
            if (!m.isDeadOrEscaped()) {
                nowAlive[i] = true;
                nowMaxHp[i] = m.maxHp;
                totalHp += std::max(0, m.curHp);
            }
        }
        if (stallTurn < 0) {
            stallTurn = bc.turn;
            stallRun = 0;
            stallMinHp = totalHp;
            stallAlive = nowAlive;
            stallMaxHp = nowMaxHp;
        } else {
            stallTurn = bc.turn;
            bool died = false, reshaped = false;
            for (int i = 0; i < 5; ++i) {
                if (stallAlive[i] && !nowAlive[i]) died = true;
                if (nowAlive[i] && (!stallAlive[i] || stallMaxHp[i] != nowMaxHp[i])) reshaped = true;
            }
            if (died || totalHp < stallMinHp) {
                stallRun = 0;
                stallMinHp = totalHp;
            } else {
                ++stallRun;
                if (reshaped) stallMinHp = totalHp;
            }
            stallAlive = nowAlive;
            stallMaxHp = nowMaxHp;
            if (stallRun >= stallTurns) {
                stalled = true;
                bc.outcome = Outcome::PLAYER_LOSS;
                loopCutTriggered = false;
                return;
            }
        }
    }
    if (!loopCut) {
        loopCutTriggered = false;
        return;
    }
    if (bc.turn != loopTurn) {
        loopSeen.clear();
        loopTurn = bc.turn;
        loopCutTriggered = false;
    }
    std::array<std::uint32_t, 10> handKeys{};
    const int nHand = std::min<int>(bc.cards.cardsInHand, 10);
    for (int h = 0; h < nHand; ++h) {
        const auto &c = bc.cards.hand[h];
        handKeys[h] = (static_cast<std::uint32_t>(c.id) << 1) | (c.upgraded ? 1U : 0U);
    }
    std::sort(handKeys.begin(), handKeys.begin() + nHand);
    int aliveCount = 0, enemyTotal = 0;
    for (int i = 0; i < bc.monsters.monsterCount && i < 5; ++i) {
        const auto &m = bc.monsters.arr[i];
        if (!m.isDeadOrEscaped()) {
            ++aliveCount;
            enemyTotal += std::max(0, m.curHp) + std::max(0, m.block);
        }
    }
    std::uint64_t sig = 14695981039346656037ULL;
    sig = fnvMix(sig, static_cast<std::uint64_t>(nHand));
    for (int h = 0; h < nHand; ++h) sig = fnvMix(sig, handKeys[h]);
    sig = fnvMix(sig, static_cast<std::uint64_t>(bc.player.curHp));
    sig = fnvMix(sig, static_cast<std::uint64_t>(aliveCount));
    for (int s = 0; s < bc.potionCapacity && s < 5; ++s) {
        sig = fnvMix(sig, static_cast<std::uint64_t>(bc.potions[s]));
    }
    const int energy = bc.player.energy;
    const int block = bc.player.block;
    LoopEntry *entry = nullptr;
    for (auto &e : loopSeen) {
        if (e.sigHash == sig) { entry = &e; break; }
    }
    int run = 1;
    bool grew = false;
    if (entry) {
        const int tol = std::max(1, entry->enemyTotal / 100);
        if (std::abs(enemyTotal - entry->enemyTotal) < tol && energy >= entry->energy && block >= entry->block) {
            run = entry->run + 1;
            grew = entry->grew || (block > entry->block);
        }
        entry->enemyTotal = enemyTotal;
        entry->energy = energy;
        entry->block = block;
        entry->run = run;
        entry->grew = grew;
    } else {
        loopSeen.push_back({sig, enemyTotal, energy, block, 1, false});
    }
    loopCutTriggered = (run >= 4) && (!grew || endTurnUnblockedDamage() <= 0);
}

void Env::afterGameStep() {
    if (!(gc.screenState == ScreenState::EVENT_SCREEN && gc.curEvent == Event::MATCH_AND_KEEP)) {
        matchFirst = -1;
        matchSeen.fill(CardId::INVALID);
    }
    if (record && gc.floorNum != lastFloor) {
        lastFloor = gc.floorNum;
        FloorEvent f{};
        f.floor = static_cast<std::int16_t>(gc.floorNum);
        f.act = static_cast<std::int8_t>(gc.act);
        f.room = gc.curRoom;
        f.event = gc.curRoom == Room::EVENT ? gc.curEvent : Event::INVALID;
        episode.floors.push_back(f);
    }
    if (!inBattle && gc.screenState == ScreenState::BATTLE && gc.outcome == GameOutcome::UNDECIDED) {
        bc = BattleContext();
        bc.init(gc);
        inBattle = true;
        resetCombatGuards();
        if (captureCombatStart && bc.outcome == Outcome::UNDECIDED) {
            combatStart = std::make_shared<const GameContext>(gc);
        }
        if (record && !episode.floors.empty()) {
            if (episode.floors.back().fought) {   // a second fight on the same floor (Colosseum): its own row
                FloorEvent again = episode.floors.back();
                again.hpAfter = again.turns = 0;
                episode.floors.push_back(again);
            }
            auto &f = episode.floors.back();
            f.fought = true;
            f.encounter = bc.encounter;
            f.hpBefore = static_cast<std::int16_t>(gc.curHp);
            f.maxHp = static_cast<std::int16_t>(gc.maxHp);
        }
        if (bc.outcome != Outcome::UNDECIDED) {
            afterBattleStep();   // the fight ended during its start (Neow's Lament + Mercury Hourglass): no input
        } else {
            updateCombatGuards();
        }
    }
}

void Env::afterBattleStep() {
    if (bc.inputState != InputState::CARD_SELECT) {
        multiSel.clear();
    }
    if (bc.outcome == Outcome::UNDECIDED) {
        updateCombatGuards();
    }
    const bool over = bc.outcome != Outcome::UNDECIDED;
    if (practice && over) {
        resetCombatGuards();
        const bool cleanWin = bc.outcome == Outcome::PLAYER_VICTORY && !bc.smoked && bc.player.curHp > 0;
        MonsterEncounter chainEnc = MonsterEncounter::INVALID;
        if (cleanWin && practiceChainSecondBoss) {
            if (gc.ascension >= 20 && gc.act == 3 && gc.curRoom == Room::BOSS
                && gc.info.encounter == gc.boss && gc.secondBoss != MonsterEncounter::INVALID
                && gc.secondBoss != gc.boss) {
                chainEnc = gc.secondBoss;
            } else if (gc.act == 4 && gc.curRoom == Room::ELITE
                       && gc.info.encounter == MonsterEncounter::SHIELD_AND_SPEAR) {
                // Chain Act 4 Shield & Spear straight into The Heart with remaining HP and potions.
                chainEnc = MonsterEncounter::THE_HEART;
            }
        }
        if (chainEnc != MonsterEncounter::INVALID) {
            gc.regainControlAction = [](GameContext &) {};
            bc.exitBattle(gc);
            if (gc.curHp > 0) {
                if (practiceAct4Chain) {
                    practiceAct4ReachedHeart = true;
                    practiceShieldHpLoss = std::max(0, practiceStartHp - gc.curHp);
                    practiceHeartEntryHp = gc.curHp;
                    practiceHeartEntryPotions = gc.potionCount;
                }
                gc.curRoom = Room::BOSS;
                if (gc.act == 4) gc.boss = chainEnc;
                ++gc.floorNum;
                const auto r = Random(gc.seed + gc.floorNum);
                gc.miscRng = r;
                gc.shuffleRng = r;
                gc.cardRandomRng = r;
                gc.relicsOnEnterRoom(Room::BOSS);
                gc.enterBattle(chainEnc);
                const std::uint64_t nextSeed = practiceSeed ^ 0x9e3779b97f4a7c15ULL;
                bc = BattleContext();
                bc.init(gc, chainEnc, &nextSeed);
                practiceChainSecondBoss = false;
                if (bc.outcome == Outcome::UNDECIDED) {
                    multiSel.clear();
                    qualityTurn = -1;
                    updateCombatGuards();
                    return;
                }
                gc.curHp = std::max<int>(0, bc.player.curHp);
                gc.outcome = bc.outcome == Outcome::PLAYER_VICTORY && !bc.smoked && gc.curHp > 0
                    ? GameOutcome::PLAYER_VICTORY : GameOutcome::PLAYER_LOSS;
                return;
            }
        }
        gc.curHp = std::max<int>(0, bc.player.curHp);
        if (practiceAct4Chain && !practiceAct4ReachedHeart) {
            practiceShieldHpLoss = std::max(0, practiceStartHp - gc.curHp);
        }
        gc.outcome = cleanWin ? GameOutcome::PLAYER_VICTORY : GameOutcome::PLAYER_LOSS;
        return;
    }
    if (record && over && !episode.floors.empty()) {
        auto &f = episode.floors.back();
        f.hpAfter = static_cast<std::int16_t>(bc.outcome == Outcome::PLAYER_LOSS ? 0 : bc.player.curHp);
        f.turns = static_cast<std::int16_t>(bc.turn);
    }
    if (bc.outcome == Outcome::PLAYER_LOSS) {
        resetCombatGuards();
        gc.outcome = GameOutcome::PLAYER_LOSS;   // the battle state stays for the final observation
        gc.curHp = 0;
        return;
    }
    if (over) {
        resetCombatGuards();
        bc.exitBattle(gc);
        inBattle = false;
        afterGameStep();
    }
}

// What a step is about to do, for the episode log: where deck / relic changes come from, and card reward picks.
void Env::logBefore(int a, Source &src, Event &ev) {
    episode.actions.push_back(static_cast<std::uint8_t>(a));
    ev = Event::INVALID;
    if (inBattle) {
        src = Source::COMBAT;
        if (a >= ACT_POTION && a < ACT_DISCARD) ++episode.potionsUsed;
        return;
    }
    if (a >= ACT_POTION && a < ACT_DISCARD) ++episode.potionsUsed;
    switch (gc.screenState) {
        case ScreenState::REWARDS: src = Source::REWARD; break;
        case ScreenState::SHOP_ROOM: src = Source::SHOP; break;
        case ScreenState::REST_ROOM: src = Source::REST; break;
        case ScreenState::BOSS_RELIC_REWARDS: src = Source::BOSS_CHEST; break;
        case ScreenState::TREASURE_ROOM: src = Source::TREASURE; break;
        case ScreenState::EVENT_SCREEN:
            src = gc.curEvent == Event::NEOW ? Source::NEOW : Source::EVENT;
            ev = gc.curEvent;
            break;
        case ScreenState::CARD_SELECT: src = pendingSource; ev = pendingEvent; break;
        default: src = Source::OTHER; break;
    }
    if (gc.floorNum == 0) {   // before the first room everything comes from Neow (its card reward, grids, relics)
        src = Source::NEOW;
        ev = Event::NEOW;
    }
    if (gc.screenState != ScreenState::REWARDS || a < ACT_CHOOSE || a >= ACT_CONFIRM) {
        return;
    }
    const auto &r = gc.info.rewardsContainer;
    auto offer = [&](int g, int picked) {
        CardOffer o{};
        o.floor = static_cast<std::int16_t>(gc.floorNum);
        o.act = static_cast<std::int8_t>(gc.act);
        o.picked = static_cast<std::int8_t>(picked);
        o.count = static_cast<std::int8_t>(std::min<int>(r.cardRewards[g].size(), 4));
        for (int k = 0; k < o.count; ++k) {
            o.cards[k] = r.cardRewards[g][k].id;
            o.upgraded[k] = r.cardRewards[g][k].upgraded;
        }
        episode.offers.push_back(o);
    };
    const auto ga = choiceAction(a - ACT_CHOOSE);
    if (ga.getRewardsActionType() == search::GameAction::RewardsActionType::CARD) {
        offer(ga.getIdx1(), ga.getIdx2() == 5 ? -1 : ga.getIdx2());   // 5: Singing Bowl, no card taken
    } else if (ga.getRewardsActionType() == search::GameAction::RewardsActionType::SKIP) {
        for (int g = 0; g < r.cardRewardCount; ++g) offer(g, -1);   // leaving with card rewards untaken
    }
}

// Master deck and relic changes since the last out-of-combat point. An upgrade shows as card X gone and X+ added.
void Env::logAfter(Source src, Event ev) {
    if (inBattle) {
        return;   // the deck is compared again when the fight ends
    }
    if (gc.screenState == ScreenState::CARD_SELECT && src != Source::OTHER) {
        pendingSource = src;   // a deck grid opened by this step (or still open): its picks belong to this source
        pendingEvent = ev;
    }
    const auto &now = gc.deck.cards;
    auto key = [](const Card &c) { return static_cast<int>(c.id) * 2 + (c.upgraded ? 1 : 0); };
    std::vector<int> before, after;
    for (const auto &c : lastDeck) before.push_back(key(c));
    for (const auto &c : now) after.push_back(key(c));
    std::sort(before.begin(), before.end());
    std::sort(after.begin(), after.end());
    std::vector<int> gone, added;
    std::set_difference(before.begin(), before.end(), after.begin(), after.end(), std::back_inserter(gone));
    std::set_difference(after.begin(), after.end(), before.begin(), before.end(), std::back_inserter(added));
    if (!gone.empty() || !added.empty()) {
        auto ev0 = [&](int k) {
            DeckEvent d{};
            d.floor = static_cast<std::int16_t>(gc.floorNum);
            d.act = static_cast<std::int8_t>(gc.act);
            d.source = src;
            d.event = ev;
            d.card = static_cast<CardId>(k / 2);
            d.upgraded = k % 2;
            return d;
        };
        for (auto it = added.begin(); it != added.end();) {
            const auto base = std::find(gone.begin(), gone.end(), *it - 1);
            if (*it % 2 == 1 && base != gone.end()) {   // X -> X+
                episode.upgraded.push_back(ev0(*it));
                gone.erase(base);
                it = added.erase(it);
            } else {
                ++it;
            }
        }
        for (int k : added) episode.added.push_back(ev0(k));
        for (int k : gone) episode.removed.push_back(ev0(k));
        lastDeck = now;
    }
    bool relicsChanged = gc.relics.size() != static_cast<int>(lastRelics.size());
    for (int i = 0; !relicsChanged && i < gc.relics.size(); ++i) relicsChanged = gc.relics.relics[i].id != lastRelics[i];
    if (relicsChanged) {   // compared in full: a swap (lose one, gain one) keeps the count
        for (const auto &r : gc.relics.relics) {
            if (std::find(lastRelics.begin(), lastRelics.end(), r.id) == lastRelics.end()) {
                episode.relics.push_back({static_cast<std::int16_t>(gc.floorNum), r.id, src});
            }
        }
        lastRelics.clear();
        for (const auto &r : gc.relics.relics) lastRelics.push_back(r.id);
    }
}

bool Env::isMultiSelect() const {
    return inBattle && bc.inputState == InputState::CARD_SELECT && isMultiTask(bc.cardSelectInfo.cardSelectTask);
}

search::GameAction Env::choiceAction(int i) const {
    if (inBattle || i < 0 || i >= N_CHOICES) {
        return {};
    }
    switch (gc.screenState) {
        case ScreenState::EVENT_SCREEN:
            return gc.curEvent == Event::MATCH_AND_KEEP ? search::GameAction() : search::GameAction(i);
        case ScreenState::REWARDS: {
            const auto all = search::GameAction::getAllActionsInState(gc);
            return i < static_cast<int>(all.size()) ? all[i] : search::GameAction();
        }
        case ScreenState::SHOP_ROOM:
            if (i < 7) return {RT::CARD, i};
            if (i < 10) return {RT::RELIC, i - 7};
            if (i < 13) return {RT::POTION, i - 10};
            if (i == SHOP_REMOVE) return search::GameAction(RT::CARD_REMOVE);
            if (i == SHOP_LEAVE) return search::GameAction(RT::SKIP);
            return {};
        case ScreenState::BOSS_RELIC_REWARDS:
        case ScreenState::CARD_SELECT:
        case ScreenState::MAP_SCREEN:
        case ScreenState::TREASURE_ROOM:
        case ScreenState::REST_ROOM:
            return search::GameAction(i);
        default:
            return {};
    }
}

int Env::choiceCount() const {
    if (inBattle) {
        if (bc.inputState != InputState::CARD_SELECT) return 0;
        return N_CHOICES;
    }
    switch (gc.screenState) {
        case ScreenState::EVENT_SCREEN: return gc.curEvent == Event::MATCH_AND_KEEP ? 12 : 16;
        case ScreenState::REWARDS: return static_cast<int>(search::GameAction::getAllActionsInState(gc).size());
        case ScreenState::SHOP_ROOM: return SHOP_LEAVE + 1;
        case ScreenState::BOSS_RELIC_REWARDS: return 4;
        case ScreenState::CARD_SELECT: return gc.info.toSelectCards.size();
        case ScreenState::MAP_SCREEN: return 7;
        case ScreenState::TREASURE_ROOM: return 2;
        case ScreenState::REST_ROOM: return 7;
        default: return 0;
    }
}

bool Env::combatChoiceValid(int i) const {
    if (bc.inputState != InputState::CARD_SELECT) {
        return false;
    }
    if (isMultiTask(bc.cardSelectInfo.cardSelectTask)) {
        if (i < 0 || i >= multiRange(bc) || i >= N_CHOICES) return false;
        const bool picked = std::find(multiSel.begin(), multiSel.end(), i) != multiSel.end();
        const int limit = bc.cardSelectInfo.cardSelectTask == CardSelectTask::SCRY ? bc.cardSelectInfo.data0 :
                          bc.cardSelectInfo.pickCount;
        return picked || multiSel.size() < std::min(limit, 10);   // picking again un-picks
    }
    return search::Action(search::ActionType::SINGLE_CARD_SELECT, i).isValidAction(bc);
}

bool Env::isValid(int a) const {
    if (done() || a < 0 || a >= N_ACTIONS) {
        return false;
    }
    if (inBattle) {
        if (bc.outcome != Outcome::UNDECIDED) return false;
        if (loopCutTriggered && bc.inputState == InputState::PLAYER_NORMAL) {
            return a == ACT_END_TURN && search::Action(search::ActionType::END_TURN).isValidAction(bc);
        }
        if (a < ACT_POTION) {
            const int h = (a - ACT_PLAY) / 5, t = (a - ACT_PLAY) % 5;
            if (bc.inputState != InputState::PLAYER_NORMAL || h >= bc.cards.cardsInHand) return false;
            if (!bc.cards.hand[h].requiresTarget() && t != 0) return false;   // one action per untargeted card
            return search::Action(search::ActionType::CARD, h, t).isValidAction(bc);
        }
        if (a < ACT_DISCARD) {
            const int s = (a - ACT_POTION) / 5, t = (a - ACT_POTION) % 5;
            if (s >= bc.potionCapacity) return false;
            if (!potionRequiresTarget(bc.potions[s]) && t != 0) return false;
            return search::Action(search::ActionType::POTION, s, t).isValidAction(bc);
        }
        if (a < ACT_END_TURN) {
            const int s = a - ACT_DISCARD;
            return s < bc.potionCapacity && search::Action(search::ActionType::POTION, s, -1).isValidAction(bc);
        }
        if (a == ACT_END_TURN) return search::Action(search::ActionType::END_TURN).isValidAction(bc);
        if (a < ACT_CONFIRM) return combatChoiceValid(a - ACT_CHOOSE);
        if (!isMultiSelect()) return false;
        // DiscardAction: exactly pickCount cards (the screen opens only when the hand holds more); Meditate: exactly
        // pickCount (the screen opens only when the discard pile holds more)
        return (bc.cardSelectInfo.cardSelectTask != CardSelectTask::DISCARD &&
                bc.cardSelectInfo.cardSelectTask != CardSelectTask::MEDITATE) ||
               static_cast<int>(multiSel.size()) == bc.cardSelectInfo.pickCount;
    }
    if (a >= ACT_POTION && a < ACT_END_TURN) {
        const bool discard = a >= ACT_DISCARD;
        const int s = discard ? a - ACT_DISCARD : (a - ACT_POTION) / 5;
        if (!discard && (a - ACT_POTION) % 5 != 0) return false;
        const auto bits = 0x80000000U | (discard ? 0x40000000U : 0U) | static_cast<std::uint32_t>(s);
        return search::GameAction(bits).isValidAction(gc);
    }
    if (a < ACT_CHOOSE || a >= ACT_CONFIRM) {
        return false;
    }
    const int i = a - ACT_CHOOSE;
    if (gc.screenState == ScreenState::EVENT_SCREEN && gc.curEvent == Event::MATCH_AND_KEEP) {
        return i < 12 && i != matchFirst && matchFaceDown(gc, i);
    }
    if (i >= choiceCount()) return false;
    const auto ga = choiceAction(i);
    return ga.bits != static_cast<std::uint32_t>(-1) && ga.isValidAction(gc);
}

void Env::mask(std::uint8_t *out) const {
    std::memset(out, 0, N_ACTIONS);
    if (done()) {
        return;
    }
    if (inBattle) {
        if (bc.inputState == InputState::CARD_SELECT) {
            for (int i = 0; i < N_CHOICES; ++i) out[ACT_CHOOSE + i] = combatChoiceValid(i);
            out[ACT_CONFIRM] = isValid(ACT_CONFIRM);
            return;
        }
        if (loopCutTriggered) {
            out[ACT_END_TURN] = search::Action(search::ActionType::END_TURN).isValidAction(bc);
            return;
        }
        for (int a = ACT_PLAY; a <= ACT_END_TURN; ++a) out[a] = isValid(a);
        return;
    }
    for (int a = ACT_POTION; a < ACT_END_TURN; ++a) out[a] = isValid(a);
    const int n = std::min(choiceCount(), N_CHOICES);
    for (int i = 0; i < n; ++i) out[ACT_CHOOSE + i] = isValid(ACT_CHOOSE + i);
}

bool Env::step(int a) {
    if (!isValid(a)) {
        return false;
    }
    ++steps;
    Source src = Source::OTHER;
    Event ev = Event::INVALID;
    if (record) logBefore(a, src, ev);
    std::array<int, 5> hpBlock{};
    std::array<bool, 5> vuln{};
    const bool quality = record && inBattle;
    if (quality) qualityBefore(a, hpBlock, vuln);
    stepValid(a);
    if (quality && inBattle) qualityAfter(a, hpBlock, vuln);
    if (record) logAfter(src, ev);
    return true;
}

// Play quality counters. Damage estimates use calculateCardDamage on the card's base damage (one hit, the card's
// other effects ignored), so the missed counts are lower bounds for multi-hit cards and upper bounds when a kill
// needs something the estimate ignores (Artifact, Intangible, damage caps).
void Env::qualityBefore(int a, std::array<int, 5> &hpBlock, std::array<bool, 5> &vuln) {
    if (bc.turn != qualityTurn) {
        qualityTurn = bc.turn;
        hitNoVuln.fill(false);
    }
    for (int i = 0; i < bc.monsters.monsterCount; ++i) {
        const auto &m = bc.monsters.arr[i];
        hpBlock[i] = m.curHp + m.block;
        vuln[i] = m.hasStatus<MS::VULNERABLE>();
    }
    lastPlayWasAttack = a >= ACT_PLAY && a < ACT_POTION && bc.inputState == InputState::PLAYER_NORMAL &&
                        bc.cards.hand[(a - ACT_PLAY) / 5].getType() == CardType::ATTACK;
    if (a != ACT_END_TURN || bc.inputState != InputState::PLAYER_NORMAL) {
        return;
    }
    ++episode.endTurns;
    bool anyPlay = false;
    for (int h = 0; h < bc.cards.cardsInHand && !anyPlay; ++h) {
        for (int t = 0; t < 5 && !anyPlay; ++t) anyPlay = isValid(ACT_PLAY + 5 * h + t);
    }
    if (!anyPlay) {
        return;
    }
    ++episode.endTurnWithPlays;

    // per playable attack: damage to each monster (one hit)
    std::array<int, 5> need{};
    int alive = 0;
    for (int i = 0; i < bc.monsters.monsterCount; ++i) {
        const auto &m = bc.monsters.arr[i];
        need[i] = m.isTargetable() ? m.curHp + m.block : 0;
        alive += m.isTargetable();
    }
    bool kill = false;
    struct Hit { int cost; std::array<int, 5> dmg; };
    fixed_list<Hit, 10> hits;
    for (int h = 0; h < bc.cards.cardsInHand; ++h) {
        const auto &c = bc.cards.hand[h];
        if (c.getType() != CardType::ATTACK) continue;
        const int base = getBaseDamage(c.getId(), c.upgraded);
        if (base <= 0) continue;
        Hit hit{c.costForTurn < 0 ? bc.player.energy : c.costForTurn, {}};
        bool playable = false;
        for (int t = 0; t < bc.monsters.monsterCount; ++t) {
            const bool can = isValid(ACT_PLAY + 5 * h + (c.requiresTarget() ? t : 0));
            if (!can || !bc.monsters.arr[t].isTargetable()) continue;
            playable = true;
            hit.dmg[t] = bc.calculateCardDamage(c, t, base);
            kill |= hit.dmg[t] >= need[t];
        }
        if (playable) hits.push_back(hit);
    }
    if (kill) ++episode.missedKill;
    if (alive == 1) {   // greedy by damage per energy, within the energy left
        int target = 0;
        while (!bc.monsters.arr[target].isTargetable()) ++target;
        std::sort(hits.begin(), hits.end(), [&](const Hit &x, const Hit &y) {
            return x.dmg[target] * std::max(y.cost, 1) > y.dmg[target] * std::max(x.cost, 1);
        });
        int energy = bc.player.energy, total = 0;
        for (const auto &hit : hits) {
            if (hit.cost <= energy) { energy -= hit.cost; total += hit.dmg[target]; }
        }
        if (total >= need[target]) ++episode.missedLethal;
    }
}

void Env::qualityAfter(int a, const std::array<int, 5> &hpBlock, const std::array<bool, 5> &vuln) {
    if (bc.turn != qualityTurn) {
        return;   // the turn ended
    }
    for (int i = 0; i < bc.monsters.monsterCount; ++i) {
        const auto &m = bc.monsters.arr[i];
        const bool nowVuln = m.hasStatus<MS::VULNERABLE>();
        if (!vuln[i] && nowVuln && hitNoVuln[i]) {
            ++episode.vulnAfterAttack;
            hitNoVuln[i] = false;
        }
        if (lastPlayWasAttack && !vuln[i] && m.curHp + m.block < hpBlock[i]) {
            hitNoVuln[i] = true;
        }
    }
}

void Env::stepValid(int a) {
    if (inBattle) {
        if (a >= ACT_CHOOSE && a < ACT_CONFIRM && isMultiSelect()) {
            const int i = a - ACT_CHOOSE;
            auto it = std::find(multiSel.begin(), multiSel.end(), i);
            if (it != multiSel.end()) {
                fixed_list<int, 10> rest;
                for (auto x : multiSel) if (x != i) rest.push_back(x);
                multiSel = rest;
            } else {
                multiSel.push_back(i);
            }
            return;
        }
        if (a == ACT_CONFIRM) {
            int bits = 0;
            for (auto x : multiSel) if (x < 10) bits |= 1 << x;   // the search encoding holds 10; order is used
            const auto order = multiSel;
            multiSel.clear();
            search::Action(search::ActionType::MULTI_CARD_SELECT, bits).executeOrdered(bc, order);
        } else if (a < ACT_POTION) {
            search::Action(search::ActionType::CARD, (a - ACT_PLAY) / 5, (a - ACT_PLAY) % 5).execute(bc);
        } else if (a < ACT_DISCARD) {
            search::Action(search::ActionType::POTION, (a - ACT_POTION) / 5, (a - ACT_POTION) % 5).execute(bc);
        } else if (a < ACT_END_TURN) {
            search::Action(search::ActionType::POTION, a - ACT_DISCARD, -1).execute(bc);
        } else if (a == ACT_END_TURN) {
            search::Action(search::ActionType::END_TURN).execute(bc);
        } else {
            search::Action(search::ActionType::SINGLE_CARD_SELECT, a - ACT_CHOOSE).execute(bc);
        }
        afterBattleStep();
        return;
    }
    if (a < ACT_END_TURN) {
        const bool discard = a >= ACT_DISCARD;
        const int s = discard ? a - ACT_DISCARD : (a - ACT_POTION) / 5;
        search::GameAction(0x80000000U | (discard ? 0x40000000U : 0U) | static_cast<std::uint32_t>(s)).execute(gc);
        afterGameStep();
        return;
    }
    const int i = a - ACT_CHOOSE;
    if (gc.screenState == ScreenState::EVENT_SCREEN && gc.curEvent == Event::MATCH_AND_KEEP) {
        matchSeen[i] = gc.info.toSelectCards[i].card.id;   // the player sees the card it flips
        if (matchFirst < 0) {
            matchFirst = i;
            return;
        }
        const int first = matchFirst;
        matchFirst = -1;
        search::GameAction(first, i).execute(gc);
        afterGameStep();
        return;
    }
    choiceAction(i).execute(gc);
    afterGameStep();
    return;
}

void Env::observe(float *out) const {
    std::uint8_t valid[N_ACTIONS];
    mask(valid);
    observe(out, valid);
}

void Env::observe(float *out, const std::uint8_t *valid) const {
    std::memset(out, 0, sizeof(float) * OBS_SIZE);

    // ---- global
    float *g = out + OBS_GLOBAL;
    const bool battle = inBattle;
    g[0] = static_cast<float>(battle ? bc.player.curHp : gc.curHp);
    g[1] = static_cast<float>(battle ? bc.player.maxHp : gc.maxHp);
    g[2] = static_cast<float>(battle ? bc.player.gold : gc.gold);
    g[3] = static_cast<float>(gc.floorNum);
    g[4] = static_cast<float>(gc.act);
    g[5] = static_cast<float>(gc.ascension);
    g[6] = static_cast<float>(battle ? static_cast<int>(ScreenState::BATTLE) : static_cast<int>(gc.screenState));
    g[7] = battle ? 1.0f : 0.0f;
    g[8] = id1(static_cast<int>(gc.curRoom));
    g[9] = gc.screenState == ScreenState::EVENT_SCREEN ? id1(static_cast<int>(gc.curEvent)) : 0.0f;
    g[10] = static_cast<float>(gc.curMapNodeX);
    g[11] = static_cast<float>(gc.curMapNodeY);
    g[12] = gc.redKey; g[13] = gc.greenKey; g[14] = gc.blueKey;
    g[15] = id1(static_cast<int>(gc.boss));   // the act's boss icon on the map (the A20 second boss stays hidden)
    const int potCap = battle ? bc.potionCapacity : gc.potionCapacity;
    g[16] = static_cast<float>(potCap);
    for (int s = 0; s < potCap && s < 5; ++s) {
        const auto p = battle ? bc.potions[s] : gc.potions[s];
        g[17 + s] = p == Potion::EMPTY_POTION_SLOT || p == Potion::INVALID ? 0.0f : id1(static_cast<int>(p));
    }
    g[22] = static_cast<float>(gc.deck.size());
    g[23] = static_cast<float>(gc.relics.size());
    g[24] = static_cast<float>(gc.map ? gc.map->burningEliteX : -1);   // the flaming elite (emerald key)
    g[25] = static_cast<float>(gc.map ? gc.map->burningEliteY : -1);
    if (battle) {
        g[26] = static_cast<float>(bc.cardSelectInfo.cardSelectTask);
        g[27] = static_cast<float>(bc.cardSelectInfo.pickCount);
        g[28] = static_cast<float>(multiSel.size());
    } else if (gc.screenState == ScreenState::CARD_SELECT) {
        g[26] = static_cast<float>(gc.info.selectScreenType);
        g[27] = static_cast<float>(gc.info.toSelectCount);
        g[28] = static_cast<float>(gc.info.haveSelectedCards.size());
    }
    g[29] = static_cast<float>(matchFirst);
    if (!battle && gc.screenState == ScreenState::TREASURE_ROOM) {
        g[30] = id1(static_cast<int>(gc.info.chestSize));   // the chest sprite; its gold stays hidden until opened
    }
    g[31] = static_cast<float>(gc.outcome);
    if (leakControl == 2) {
        g[30] = static_cast<float>(gc.cardRng.counter);
    }

    // ---- relics (ids in pickup order; the number shown on the relic + 1, 0 when none)
    for (int i = 0; i < gc.relics.size() && i < MAX_RELICS; ++i) {
        const auto &r = gc.relics.relics[i];
        out[OBS_RELICS + RELIC_W * i] = id1(static_cast<int>(r.id));
        out[OBS_RELICS + RELIC_W * i + 1] = id1(shownRelicCounter(r, battle, bc, gc));
    }

    // ---- map: room symbol + edges (bit 0: x-1, bit 1: x, bit 2: x+1)
    if (gc.map) {
        for (int y = 0; y < 15; ++y) {
            for (int x = 0; x < 7; ++x) {
                const auto &n = gc.map->getNode(x, y);
                if (n.edgeCount == 0 && n.parentCount == 0) continue;
                float *m = out + OBS_MAP + MAP_W * (7 * y + x);
                m[0] = id1(static_cast<int>(n.room));
                int bits = 0;
                for (int e = 0; e < n.edgeCount; ++e) bits |= 1 << (n.edges[e] - x + 1);
                m[1] = static_cast<float>(bits);
            }
        }
    }

    // ---- choices
    float *c = out + OBS_CHOICES;
    auto choice = [&](int i, ChoiceKind k, float a0 = 0, float a1 = 0, float a2 = 0, float a3 = 0) {
        float *q = c + CHOICE_W * i;
        q[0] = static_cast<float>(k); q[1] = a0; q[2] = a1; q[3] = a2; q[4] = a3;
        q[5] = valid[ACT_CHOOSE + i];
    };
    auto cardChoice = [&](int i, CardId id, bool up, float extra = 0, float extra2 = 0) {
        choice(i, ChoiceKind::CARD, id1(static_cast<int>(id)), up ? 1.0f : 0.0f, extra, extra2);
    };
    auto instanceChoice = [&](int i, const CardInstance &card, bool picked = false) {
        cardChoice(i, card.id, card.upgraded, picked ? 1.0f : 0.0f,
                   card.usesSpecialData() ? static_cast<float>(card.specialData) : 0.0f);
    };
    if (battle && bc.inputState == InputState::CARD_SELECT) {
        const auto task = bc.cardSelectInfo.cardSelectTask;
        switch (task) {
            case CardSelectTask::CODEX:
            case CardSelectTask::DISCOVERY:
                for (int i = 0; i < 3; ++i) cardChoice(i, bc.cardSelectInfo.cards[i], false);
                if (task == CardSelectTask::CODEX || bc.cardSelectInfo.discovery_CanSkip()) {
                    choice(3, ChoiceKind::SKIP);
                }
                break;
            case CardSelectTask::EXHUME:
                for (int i = 0; i < bc.cards.exhaustPile.size() && i < N_CHOICES; ++i)
                    instanceChoice(i, bc.cards.exhaustPile[i]);
                break;
            case CardSelectTask::HEADBUTT:
            case CardSelectTask::HOLOGRAM:
            case CardSelectTask::LIQUID_MEMORIES_POTION:
                for (int i = 0; i < bc.cards.discardPile.size() && i < N_CHOICES; ++i)
                    instanceChoice(i, bc.cards.discardPile[i]);
                break;
            case CardSelectTask::SEEK:
            case CardSelectTask::SECRET_TECHNIQUE:
            case CardSelectTask::SECRET_WEAPON: {
                int order[CardManager::MAX_GROUP_SIZE];
                const int n = task == CardSelectTask::SEEK ? bc.seekGridOrder(order) : bc.drawGridOrder(order);
                for (int i = 0; i < n && i < N_CHOICES; ++i)
                    instanceChoice(i, bc.cards.drawPile[order[i]]);
                break;
            }
            case CardSelectTask::OMNISCIENCE: {
                int order[CardManager::MAX_GROUP_SIZE];
                const int n = bc.seekGridOrder(order);
                for (int i = 0; i < n && i < N_CHOICES; ++i)
                    instanceChoice(i, bc.cards.drawPile[order[i]]);
                break;
            }
            case CardSelectTask::SCRY: {   // grid 0 = draw pile top; a1 = picked
                const int size = static_cast<int>(bc.cards.drawPile.size());
                for (int i = 0; i < bc.cardSelectInfo.data0 && i < N_CHOICES; ++i) {
                    const bool picked = std::find(multiSel.begin(), multiSel.end(), i) != multiSel.end();
                    const auto &c = bc.cards.drawPile[size - 1 - i];
                    instanceChoice(i, c, picked);
                }
                break;
            }
            case CardSelectTask::MEDITATE:   // discard pile order; a1 = picked
                for (int i = 0; i < bc.cards.discardPile.size() && i < N_CHOICES; ++i) {
                    const bool picked = std::find(multiSel.begin(), multiSel.end(), i) != multiSel.end();
                    instanceChoice(i, bc.cards.discardPile[i], picked);
                }
                break;
            case CardSelectTask::WISH: {   // the option cards (upgraded with Wish+)
                const CardId opts[3] = {CardId::BECOME_ALMIGHTY, CardId::FAME_AND_FORTUNE, CardId::LIVE_FOREVER};
                for (int i = 0; i < 3; ++i) cardChoice(i, opts[i], bc.cardSelectInfo.data0 != 0);
                break;
            }
            case CardSelectTask::STANCE_CHOICE:   // a0 = Stance + 1: Wrath, Calm
                choice(0, ChoiceKind::EVENT_OPTION, static_cast<float>(static_cast<int>(Stance::WRATH) + 1));
                choice(1, ChoiceKind::EVENT_OPTION, static_cast<float>(static_cast<int>(Stance::CALM) + 1));
                break;
            case CardSelectTask::FOREIGN_INFLUENCE:
                for (int i = 0; i < 3; ++i) cardChoice(i, bc.cardSelectInfo.cards[i], false);
                choice(3, ChoiceKind::SKIP);
                break;
            default:   // hand selects
                for (int i = 0; i < bc.cards.cardsInHand; ++i) {
                    const bool picked = std::find(multiSel.begin(), multiSel.end(), i) != multiSel.end();
                    instanceChoice(i, bc.cards.hand[i], picked);
                }
                break;
        }
    } else if (!battle) {
        const auto &in = gc.info;
        switch (gc.screenState) {
            case ScreenState::EVENT_SCREEN:
                if (gc.curEvent == Event::MATCH_AND_KEEP) {
                    for (int i = 0; i < 12; ++i) {
                        choice(i, ChoiceKind::MATCH_CARD, id1(static_cast<int>(matchSeen[i])) - (matchSeen[i] == CardId::INVALID),
                               matchFaceDown(gc, i) ? 1.0f : 0.0f, i == matchFirst ? 1.0f : 0.0f);
                    }
                } else if (gc.curEvent == Event::NEOW) {
                    for (int i = 0; i < 4; ++i) {
                        choice(i, ChoiceKind::NEOW_OPTION, id1(static_cast<int>(in.neowRewards[i].r)),
                               id1(static_cast<int>(in.neowRewards[i].d)));
                    }
                } else {
                    for (int i = 0; i < 16; ++i) {
                        if (!valid[ACT_CHOOSE + i]) continue;
                        choice(i, ChoiceKind::EVENT_OPTION, static_cast<float>(i));
                        putEventOffer(c + CHOICE_W * i, gc, i);
                    }
                }
                break;
            case ScreenState::REWARDS: {
                const auto &r = in.rewardsContainer;
                const auto all = search::GameAction::getAllActionsInState(gc);
                int goldSeen = 0;
                for (int i = 0; i < static_cast<int>(all.size()) && i < N_CHOICES; ++i) {
                    const auto &ga = all[i];
                    switch (ga.getRewardsActionType()) {
                        case RT::GOLD: choice(i, ChoiceKind::GOLD, static_cast<float>(r.gold[ga.getIdx1()])); break;
                        case RT::CARD: {
                            if (ga.getIdx2() == 5) {   // +2 max hp in place of this reward's card
                                choice(i, ChoiceKind::SINGING_BOWL, 0, 0, static_cast<float>(ga.getIdx1()));
                                break;
                            }
                            const auto &cd = r.cardRewards[ga.getIdx1()][ga.getIdx2()];
                            cardChoice(i, cd.id, cd.upgraded, static_cast<float>(ga.getIdx1()));
                            break;
                        }
                        case RT::RELIC: choice(i, ChoiceKind::RELIC, id1(static_cast<int>(r.relics[ga.getIdx1()]))); break;
                        case RT::POTION: choice(i, ChoiceKind::POTION, id1(static_cast<int>(r.potions[ga.getIdx1()]))); break;
                        case RT::KEY: choice(i, ChoiceKind::KEY, r.emeraldKey ? 1.0f : 2.0f); break;
                        default: choice(i, ChoiceKind::SKIP); break;
                    }
                }
                break;
            }
            case ScreenState::SHOP_ROOM: {
                const auto &sh = in.shop;
                for (int i = 0; i < 7; ++i)
                    if (sh.cardPrice(i) != -1) cardChoice(i, sh.cards[i].id, sh.cards[i].upgraded, static_cast<float>(sh.cardPrice(i)));
                for (int i = 0; i < 3; ++i)
                    if (sh.relicPrice(i) != -1)
                        choice(7 + i, ChoiceKind::RELIC, id1(static_cast<int>(sh.relics[i])), 0, static_cast<float>(sh.relicPrice(i)));
                for (int i = 0; i < 3; ++i)
                    if (sh.potionPrice(i) != -1)
                        choice(10 + i, ChoiceKind::POTION, id1(static_cast<int>(sh.potions[i])), 0, static_cast<float>(sh.potionPrice(i)));
                if (sh.removeCost != -1) choice(SHOP_REMOVE, ChoiceKind::CARD_REMOVE, 0, 0, static_cast<float>(sh.removeCost));
                choice(SHOP_LEAVE, ChoiceKind::SKIP);
                break;
            }
            case ScreenState::BOSS_RELIC_REWARDS:
                for (int i = 0; i < 3; ++i) choice(i, ChoiceKind::RELIC, id1(static_cast<int>(in.bossRelics[i])));
                choice(3, ChoiceKind::SKIP);
                break;
            case ScreenState::CARD_SELECT:
                for (int i = 0; i < in.toSelectCards.size() && i < N_CHOICES; ++i) {
                    const auto &card = in.toSelectCards[i].card;
                    cardChoice(i, card.id, card.upgraded, 0.0f, static_cast<float>(card.misc));
                }
                break;
            case ScreenState::MAP_SCREEN:
                if (gc.curMapNodeY == 14) {
                    choice(0, ChoiceKind::MAP_NODE, 0, id1(static_cast<int>(Room::BOSS)));
                } else {
                    const int y = gc.curMapNodeY + 1;
                    for (int x = 0; x < 7; ++x)
                        if (valid[ACT_CHOOSE + x])
                            choice(x, ChoiceKind::MAP_NODE, static_cast<float>(x), id1(static_cast<int>(gc.map->getNode(x, y).room)));
                }
                break;
            case ScreenState::TREASURE_ROOM:
                choice(0, ChoiceKind::OPEN_CHEST);
                choice(1, ChoiceKind::SKIP);
                break;
            case ScreenState::REST_ROOM:
                for (int i = 0; i < 7; ++i) if (valid[ACT_CHOOSE + i]) choice(i, ChoiceKind::REST_OPTION, static_cast<float>(i));
                break;
            default:
                break;
        }
    }

    // ---- master deck (deck order, as the deck view shows it)
    for (int i = 0; i < gc.deck.size() && i < MAX_DECK; ++i) {
        const auto &card = gc.deck.cards[i];
        float *row = out + OBS_DECK + CARD_W * i;
        putCard(row, card.id, card.upgraded);
        row[2] = static_cast<float>(card.misc);
    }
    if (inBattle) {   // Lesson Learned upgrades the master deck at once in the game; the sim applies it on exit
        for (auto i : bc.watcher.lessonUpgrades) {
            if (i >= 0 && i < gc.deck.size() && i < MAX_DECK) {
                const auto &c = gc.deck.cards[i];
                putCard(out + OBS_DECK + CARD_W * i, c.id, true);
            }
        }
    }

    // ---- character block (v2): the character is on screen everywhere; stance / orbs / retains only in combat
    float *cl = out + OBS_CLASS;
    cl[0] = id1(static_cast<int>(gc.cc));

    if (!battle) {
        return;
    }

    cl[1] = static_cast<float>(bc.player.stance);
    cl[2] = static_cast<float>(bc.player.orbSlots);
    for (int o = 0; o < bc.player.orbSlots && o < MAX_ORBS; ++o) {   // orb type + 1 (0 = empty slot), passive, evoke
        cl[CLASS_ORBS + ORB_W * o] = static_cast<float>(bc.player.orbs[o]) + 1.0f;
        cl[CLASS_ORBS + ORB_W * o + 1] = static_cast<float>(bc.player.orbPassive(o));
        cl[CLASS_ORBS + ORB_W * o + 2] = static_cast<float>(bc.player.orbEvoke(o));
    }
    // Defect: Storm, Heatsinks, Machine Learning, Self Repair amounts; Lightning / Frost channeled this combat
    cl[CLASS_DEFECT] = static_cast<float>(bc.player.stormAmount);
    cl[CLASS_DEFECT + 1] = static_cast<float>(bc.player.heatsinkAmount);
    cl[CLASS_DEFECT + 2] = static_cast<float>(bc.player.machineLearningAmount);
    cl[CLASS_DEFECT + 3] = static_cast<float>(bc.player.selfRepairAmount);
    cl[CLASS_DEFECT + 4] = static_cast<float>(bc.player.lightningChanneledThisCombat);
    cl[CLASS_DEFECT + 5] = static_cast<float>(bc.player.frostChanneledThisCombat);
    // Watcher: Mental Fortress, Rushdown amounts (powers without a PlayerStatus entry; stance is cl[1])
    cl[CLASS_WATCHER] = static_cast<float>(bc.watcher.mentalFortress);
    cl[CLASS_WATCHER + 1] = static_cast<float>(bc.watcher.rushdown);
    for (int h = 0; h < bc.cards.cardsInHand && h < 10; ++h) {
        const auto &ci = bc.cards.hand[h];
        cl[CLASS_RETAIN + h] = ci.retain || ci.hasSelfRetain() ? 1.0f : 0.0f;
    }
    // Silent: Well-Laid Plans retain amount, the first 4 Nightmare copies due next turn (card id + 1, upgraded, count)
    cl[CLASS_SILENT] = static_cast<float>(bc.player.retainCardsAmount);
    for (int k = 0; k < static_cast<int>(bc.nightmares.size()) && k < 4; ++k) {
        cl[CLASS_SILENT + 1 + 3 * k] = id1(static_cast<int>(bc.nightmares[k].first.id));
        cl[CLASS_SILENT + 2 + 3 * k] = bc.nightmares[k].first.upgraded ? 1.0f : 0.0f;
        cl[CLASS_SILENT + 3 + 3 * k] = static_cast<float>(bc.nightmares[k].second);
    }

    // ---- player
    const auto &p = bc.player;
    float *pl = out + OBS_PLAYER;
    pl[0] = static_cast<float>(p.curHp); pl[1] = static_cast<float>(p.maxHp); pl[2] = static_cast<float>(p.block);
    pl[3] = static_cast<float>(p.energy); pl[4] = static_cast<float>(bc.turn);
    pl[5] = static_cast<float>(bc.cards.cardsInHand); pl[6] = static_cast<float>(bc.cards.drawPile.size());
    pl[7] = static_cast<float>(bc.inputState);
    pl[8] = static_cast<float>(p.energyPerTurn);
    pl[9] = static_cast<float>(p.cardsPlayedThisTurn);
    pl[10] = static_cast<float>(p.attacksPlayedThisTurn);
    pl[11] = static_cast<float>(p.cardsDiscardedThisTurn);
    pl[12] = static_cast<float>(p.skillsPlayedThisTurn);
    pl[13] = static_cast<float>(p.orangePelletsCardTypesPlayed.to_ulong());
    pl[14] = static_cast<float>(p.lastTargetedMonster);
    for (int i = 1; i < N_PLAYER_STATUS; ++i) {
        const auto st = static_cast<PlayerStatus>(i);
        if (!p.hasStatusRuntime(st)) continue;
        const bool flagOnly = st != PlayerStatus::ARTIFACT && st != PlayerStatus::DEXTERITY &&
                              st != PlayerStatus::FOCUS && st != PlayerStatus::STRENGTH && !p.statusMap.count(st);
        pl[N_PLAYER_BASE + i] = flagOnly ? 1.0f : static_cast<float>(p.getStatusRuntime(st));
    }

    // ---- monsters (sim slots = target indices)
    for (int i = 0; i < bc.monsters.monsterCount && i < 5; ++i) {
        const auto &m = bc.monsters.arr[i];
        float *q = out + OBS_MONSTERS + MONSTER_W * i;
        q[0] = id1(static_cast<int>(m.id));
        q[1] = static_cast<float>(m.curHp); q[2] = static_cast<float>(m.maxHp); q[3] = static_cast<float>(m.block);
        q[4] = m.isDeadOrEscaped() ? 1.0f : 0.0f; q[5] = m.halfDead ? 1.0f : 0.0f;
        q[6] = m.isTargetable() ? 1.0f : 0.0f;
        // intent as drawn (none under Runic Dome), and the damage number and hit count an attack intent shows
        if (!m.isDeadOrEscaped()) {
            const auto intent = getVisibleIntent(m, bc);
            q[7] = id1(static_cast<int>(intent));
            if (intent <= Intent::ATTACK_DEFEND) {
                const auto dmg = m.getMoveBaseDamage(bc);
                q[8] = static_cast<float>(m.calculateDamageToPlayer(bc, dmg.damage));
                q[9] = static_cast<float>(dmg.attackCount);
            }
        }
        q[10] = static_cast<float>(m.moveHistory[1]);
        q[11] = static_cast<float>(publicMonsterMisc(m));
        for (int k = static_cast<int>(MonsterStatus::ARTIFACT); k < N_MONSTER_STATUS; ++k) {
            const auto st = static_cast<MonsterStatus>(k);
            if (st == MonsterStatus::STRENGTH) {
                q[MONSTER_BASE + k] = static_cast<float>(m.strength);
            } else if (m.hasStatusInternal(st)) {
                q[MONSTER_BASE + k] = static_cast<float>(m.getStatusInternal(st));
            }
        }
    }

    // ---- hand
    for (int h = 0; h < bc.cards.cardsInHand; ++h) {
        const auto &ci = bc.cards.hand[h];
        float *q = out + OBS_HAND + HAND_W * h;
        putCard(q, ci.id, ci.upgraded);
        q[2] = ci.isFreeToPlay(bc) ? 0.0f : static_cast<float>(ci.costForTurn);
        bool playable = false;
        for (int t = 0; t < 5 && !playable; ++t) playable = valid[ACT_PLAY + 5 * h + t];
        q[3] = playable ? 1.0f : 0.0f;
        q[4] = ci.requiresTarget() ? 1.0f : 0.0f;
        q[5] = std::find(multiSel.begin(), multiSel.end(), h) != multiSel.end() ? 1.0f : 0.0f;
        q[6] = ci.usesSpecialData() ? static_cast<float>(ci.specialData) : 0.0f;
    }

    // ---- piles: the draw pile sorted (its order is hidden), discard and exhaust in pile order
    // a pile can hold more than MAX_PILE cards: sort the whole pile first, else the cut depends on the hidden order
    thread_local std::vector<std::array<int, 3>> keys;
    keys.clear();
    for (const auto &ci : bc.cards.drawPile) {
        keys.push_back({static_cast<int>(ci.id), ci.upgraded, ci.usesSpecialData() ? ci.specialData : 0});
    }
    if (leakControl != 1) {
        std::sort(keys.begin(), keys.end());
    }
    const int nd = std::min<int>(static_cast<int>(keys.size()), MAX_PILE);
    for (int i = 0; i < nd; ++i) {
        float *row = out + OBS_DRAW + CARD_W * i;
        putCard(row, static_cast<CardId>(keys[i][0]), keys[i][1] != 0);
        row[2] = static_cast<float>(keys[i][2]);
    }
    const auto putPile = [&](const auto &pile, float *rows) {
        for (int i = 0; i < pile.size() && i < MAX_PILE; ++i) {
            const auto &card = pile[i];
            float *row = rows + CARD_W * i;
            putCard(row, card.id, card.upgraded);
            row[2] = card.usesSpecialData() ? static_cast<float>(card.specialData) : 0.0f;
        }
    };
    putPile(bc.cards.discardPile, out + OBS_DISCARD);
    putPile(bc.cards.exhaustPile, out + OBS_EXHAUST);
}

int Env::endTurnUnblockedDamage() const {
    if (!inBattle || done()) return 0;
    const auto &p = bc.player;
    int block = p.block;
    if (!p.hasStatusRuntime(PlayerStatus::NO_BLOCK)) {
        if (p.hasRelicRuntime(RelicId::ORICHALCUM) && block == 0) block += 6;
        if (p.hasStatusRuntime(PlayerStatus::METALLICIZE)) block += p.getStatusRuntime(PlayerStatus::METALLICIZE);
        if (p.hasStatusRuntime(PlayerStatus::PLATED_ARMOR)) block += p.getStatusRuntime(PlayerStatus::PLATED_ARMOR);
        if (p.stance == Stance::CALM && p.hasStatusRuntime(PlayerStatus::LIKE_WATER))
            block += p.getStatusRuntime(PlayerStatus::LIKE_WATER);
        for (int o = 0; o < p.orbSlots && o < Player::MAX_ORBS; ++o) {
            if (p.orbs[o] == Orb::FROST) block += p.orbPassive(o);
        }
    }
    const bool intangible = p.hasStatusRuntime(PlayerStatus::INTANGIBLE);
    const bool hasTorii = p.hasRelicRuntime(RelicId::TORII);
    const bool hasRod = p.hasRelicRuntime(RelicId::TUNGSTEN_ROD);
    int buffers = p.hasStatusRuntime(PlayerStatus::BUFFER) ? p.getStatusRuntime(PlayerStatus::BUFFER) : 0;
    int hpLoss = 0;
    for (int t = 0; t < bc.monsters.monsterCount && t < 5; ++t) {
        const auto &m = bc.monsters.arr[t];
        if (m.isDeadOrEscaped()) continue;
        const auto intent = getVisibleIntent(m, bc);
        if (intent == Intent::NONE || intent == Intent::UNKNOWN || intent == Intent::DEBUG) return 1;
        if (intent <= Intent::ATTACK_DEFEND) {
            const auto hit = m.getMoveBaseDamage(bc);
            int perHit = m.calculateDamageToPlayer(bc, hit.damage);
            if (intangible && perHit > 1) perHit = 1;
            for (int k = 0; k < hit.attackCount; ++k) {
                int dmg = perHit;
                const int absorbed = std::min(block, dmg);
                block -= absorbed;
                dmg -= absorbed;
                if (dmg > 0) {
                    if (hasTorii && dmg >= 2 && dmg <= 5) dmg = 1;
                    if (buffers > 0) { --buffers; dmg = 0; }
                    else if (hasRod) dmg = std::max(0, dmg - 1);
                    hpLoss += dmg;
                }
            }
        }
    }
    return hpLoss;
}

void Env::actionPreviews(float *out, const std::uint8_t *valid) const {
    std::fill_n(out, N_ACTIONS * ACTION_PREVIEW_W, 0.0f);
    if (!inBattle || bc.inputState != InputState::PLAYER_NORMAL || done()) return;

    const auto &p = bc.player;
    const bool hasBoot = p.hasRelicRuntime(RelicId::THE_BOOT);
    const bool hasKrane = p.hasRelicRuntime(RelicId::PAPER_KRANE);
    const bool hasTorii = p.hasRelicRuntime(RelicId::TORII);
    const bool hasRod = p.hasRelicRuntime(RelicId::TUNGSTEN_ROD);
    const bool hasOrichalcum = p.hasRelicRuntime(RelicId::ORICHALCUM);
    const bool hasCables = p.hasRelicRuntime(RelicId::GOLD_PLATED_CABLES);
    const bool hasElectro = p.hasStatusRuntime(PlayerStatus::ELECTRO);
    const bool noBlock = p.hasStatusRuntime(PlayerStatus::NO_BLOCK);
    const bool intangible = p.hasStatusRuntime(PlayerStatus::INTANGIBLE);
    const int baseBuffers = p.hasStatusRuntime(PlayerStatus::BUFFER) ? p.getStatusRuntime(PlayerStatus::BUFFER) : 0;

    int nonOrbEotBlock = 0;
    if (!noBlock) {
        if (p.hasStatusRuntime(PlayerStatus::METALLICIZE)) nonOrbEotBlock += p.getStatusRuntime(PlayerStatus::METALLICIZE);
        if (p.hasStatusRuntime(PlayerStatus::PLATED_ARMOR)) nonOrbEotBlock += p.getStatusRuntime(PlayerStatus::PLATED_ARMOR);
        if (p.stance == Stance::CALM && p.hasStatusRuntime(PlayerStatus::LIKE_WATER))
            nonOrbEotBlock += p.getStatusRuntime(PlayerStatus::LIKE_WATER);
    }

    int beatOfDeath = 0;
    int aliveCount = 0;
    bool unknownIntent = false;
    std::array<int, 5> monPerHit{};
    std::array<int, 5> monHits{};
    std::array<bool, 5> monAlreadyWeak{};
    for (int t = 0; t < bc.monsters.monsterCount && t < 5; ++t) {
        const auto &m = bc.monsters.arr[t];
        if (m.isDeadOrEscaped()) continue;
        ++aliveCount;
        if (m.hasStatusInternal(MonsterStatus::BEAT_OF_DEATH))
            beatOfDeath += m.getStatusInternal(MonsterStatus::BEAT_OF_DEATH);
        monAlreadyWeak[t] = m.hasStatusInternal(MonsterStatus::WEAK);
        const auto intent = getVisibleIntent(m, bc);
        if (intent == Intent::NONE || intent == Intent::UNKNOWN || intent == Intent::DEBUG) {
            unknownIntent = true;
        } else if (intent <= Intent::ATTACK_DEFEND) {
            const auto hit = m.getMoveBaseDamage(bc);
            monPerHit[t] = m.calculateDamageToPlayer(bc, hit.damage);
            monHits[t] = hit.attackCount;
        }
    }

    // Lightweight stack-only orb simulator for Defect cards/potions/END_TURN (100% public state, zero RNG peeks).
    struct OrbSim {
        std::array<Orb, Player::MAX_ORBS> orbs{};
        std::array<int, Player::MAX_ORBS> dark{};
        int slots = 0;
        int focus = 0;
        int artifact = 0;
        bool electro = false;
        bool cables = false;
        bool noBlock = false;
        int extraBlock = 0;
        int extraEnergy = 0;
        int extraDmgTotal = 0;
        int extraHits = 0;
        int maxOrbHit = 0;
        int extraKills = 0;
        std::uint8_t killedMask = 0;
        std::uint8_t lockOnAddedMask = 0;
        std::array<int, 5> monHp{};
        std::array<int, 5> monBlock{};
        std::array<int, 5> monInv{};
        std::array<bool, 5> monAlive{};
        std::array<bool, 5> monLockOn{};
        std::array<bool, 5> monIntangible{};
        int alive = 0;
        int monCount = 0;

        int passive(int i) const {
            switch (orbs[i]) {
                case Orb::LIGHTNING: return std::max(0, 3 + focus);
                case Orb::FROST: return std::max(0, 2 + focus);
                case Orb::DARK: return std::max(0, 6 + focus);
                case Orb::FUSION: return 1;
                default: return 0;
            }
        }
        int evokeAmt(int i) const {
            switch (orbs[i]) {
                case Orb::LIGHTNING: return std::max(0, 8 + focus);
                case Orb::FROST: return std::max(0, 5 + focus);
                case Orb::DARK: return dark[i];
                case Orb::FUSION: return 2;
                default: return 0;
            }
        }
        int filledCount() const {
            int n = 0;
            for (int i = 0; i < slots; ++i) n += (orbs[i] != Orb::EMPTY);
            return n;
        }
        int distinctTypes() const {
            bool seen[8]{};
            int n = 0;
            for (int i = 0; i < slots; ++i) {
                const int o = static_cast<int>(orbs[i]);
                if (o != 0 && !seen[o]) { seen[o] = true; ++n; }
            }
            return n;
        }
        int lockOnDmg(int t, int amt) const {
            const bool lo = monLockOn[t] || ((lockOnAddedMask & (1U << t)) != 0);
            return lo ? static_cast<int>(static_cast<float>(amt) * 1.5f) : amt;
        }
        int dealOrbDmg(int t, int baseAmt, bool recordImmediate) {
            if (t < 0 || t >= monCount || !monAlive[t] || baseAmt <= 0 || monInv[t] <= 0) return 0;
            int d = lockOnDmg(t, baseAmt);
            if (monIntangible[t]) d = std::min(1, d);
            const int absb = std::min(monBlock[t], d);
            monBlock[t] -= absb;
            d -= absb;
            int lost = 0;
            if (d > 0) {
                d = std::min(d, monInv[t]);
                d = std::min(d, monHp[t]);
                monHp[t] -= d;
                monInv[t] -= d;
                lost = d;
                if (recordImmediate) extraDmgTotal += lost;
                if (monHp[t] <= 0) {
                    monAlive[t] = false;
                    --alive;
                    killedMask |= static_cast<std::uint8_t>(1U << t);
                    if (recordImmediate) ++extraKills;
                }
            }
            return lost;
        }
        void applyDirectHits(int t, int perHit, int nHits, bool isAttack, bool hasBoot,
                             int &outHpLoss, int &outKills) {
            if (t < 0 || t >= monCount || !monAlive[t] || perHit <= 0 || nHits <= 0) return;
            for (int k = 0; k < nHits && monAlive[t] && monInv[t] > 0; ++k) {
                int d = monIntangible[t] ? std::min(1, perHit) : perHit;
                const int absb = std::min(monBlock[t], d);
                monBlock[t] -= absb;
                d -= absb;
                if (d > 0) {
                    if (isAttack && hasBoot && d < 5) d = 5;
                    d = std::min(d, monInv[t]);
                    d = std::min(d, monHp[t]);
                    monHp[t] -= d;
                    monInv[t] -= d;
                    outHpLoss += d;
                    if (monHp[t] <= 0) {
                        monAlive[t] = false;
                        --alive;
                        killedMask |= static_cast<std::uint8_t>(1U << t);
                        ++outKills;
                    }
                }
            }
        }
        void evokeSlot0(bool remove, const MonsterGroup &mg) {
            if (slots <= 0 || orbs[0] == Orb::EMPTY) return;
            const Orb kind = orbs[0];
            const int amt = evokeAmt(0);
            if (kind == Orb::FROST) {
                if (!noBlock) extraBlock += amt;
            } else if (kind == Orb::FUSION) {
                extraEnergy += amt;
            } else if (kind == Orb::DARK) {
                int target = -1;
                for (int i = 0; i < mg.gameCount; ++i) {
                    const int s = mg.gameSlot[i];
                    if (s < 0 || s >= monCount || !monAlive[s]) continue;
                    if (target == -1 || monHp[s] < monHp[target]) target = s;
                }
                if (target >= 0 && amt > 0) {
                    ++extraHits;
                    maxOrbHit = std::max(maxOrbHit, lockOnDmg(target, amt));
                    dealOrbDmg(target, amt, true);
                }
            } else if (kind == Orb::LIGHTNING) {
                if (amt > 0 && alive > 0) {
                    ++extraHits;
                    if (electro) {
                        for (int i = 0; i < mg.gameCount; ++i) {
                            const int s = mg.gameSlot[i];
                            if (s < 0 || s >= monCount || !monAlive[s]) continue;
                            maxOrbHit = std::max(maxOrbHit, lockOnDmg(s, amt));
                            dealOrbDmg(s, amt, true);
                        }
                    } else if (alive == 1) {
                        for (int s = 0; s < monCount; ++s) {
                            if (monAlive[s]) {
                                maxOrbHit = std::max(maxOrbHit, lockOnDmg(s, amt));
                                dealOrbDmg(s, amt, true);
                                break;
                            }
                        }
                    } else {
                        // Random target among alive enemies: expected unblocked damage, conservative kills = 0.
                        float expLoss = 0.0f;
                        int nAlive = 0;
                        for (int s = 0; s < monCount; ++s) {
                            if (!monAlive[s]) continue;
                            const int ld = lockOnDmg(s, amt);
                            maxOrbHit = std::max(maxOrbHit, ld);
                            int d = monIntangible[s] ? std::min(1, ld) : ld;
                            d = std::max(0, d - monBlock[s]);
                            d = std::min(d, std::min(monInv[s], monHp[s]));
                            expLoss += static_cast<float>(d);
                            ++nAlive;
                        }
                        if (nAlive > 0) extraDmgTotal += static_cast<int>(expLoss / nAlive);
                    }
                }
            }
            if (remove) {
                for (int i = 1; i < slots; ++i) {
                    orbs[i - 1] = orbs[i];
                    dark[i - 1] = dark[i];
                }
                orbs[slots - 1] = Orb::EMPTY;
                dark[slots - 1] = 0;
            }
        }
        void channel(Orb orb, const MonsterGroup &mg, int darkVal = 6) {
            if (slots <= 0) return;
            for (int i = 0; i < slots; ++i) {
                if (orbs[i] == Orb::EMPTY) {
                    orbs[i] = orb;
                    dark[i] = (orb == Orb::DARK ? darkVal : 0);
                    return;
                }
            }
            evokeSlot0(true, mg);
            orbs[slots - 1] = orb;
            dark[slots - 1] = (orb == Orb::DARK ? darkVal : 0);
        }
        void increaseSlots(int n) {
            const int target = std::min<int>(Player::MAX_ORBS, slots + n);
            for (int i = slots; i < target; ++i) { orbs[i] = Orb::EMPTY; dark[i] = 0; }
            slots = target;
        }
        void decreaseSlots(int n) {
            for (int k = 0; k < n && slots > 0; ++k) {
                --slots;
                orbs[slots] = Orb::EMPTY;
                dark[slots] = 0;
            }
        }
        void addFocus(int delta, bool isDebuff) {
            if (isDebuff && delta < 0) {
                if (artifact > 0) { --artifact; return; }
            }
            focus += delta;
        }
        void darkImpulse() {
            for (int i = 0; i < slots; ++i) {
                if (orbs[i] == Orb::DARK) dark[i] += passive(i);
            }
            if (cables && slots > 0 && orbs[0] == Orb::DARK) dark[0] += passive(0);
        }
        int endOfTurnOrbs(const MonsterGroup &mg) {
            int frostBlock = 0;
            auto triggerSlot = [&](int i) {
                if (orbs[i] == Orb::FROST) {
                    if (!noBlock) frostBlock += passive(i);
                } else if (orbs[i] == Orb::LIGHTNING) {
                    const int amt = passive(i);
                    if (amt <= 0 || alive <= 0) return;
                    if (electro) {
                        for (int j = 0; j < mg.gameCount; ++j) {
                            const int s = mg.gameSlot[j];
                            if (s >= 0 && s < monCount && monAlive[s]) dealOrbDmg(s, amt, false);
                        }
                    } else if (alive == 1) {
                        for (int s = 0; s < monCount; ++s) {
                            if (monAlive[s]) { dealOrbDmg(s, amt, false); break; }
                        }
                    }
                }
            };
            for (int i = 0; i < slots; ++i) triggerSlot(i);
            if (cables && slots > 0 && orbs[0] != Orb::EMPTY) triggerSlot(0);
            return frostBlock;
        }
    };

    OrbSim baseOrbSim{};
    baseOrbSim.slots = std::clamp<int>(p.orbSlots, 0, Player::MAX_ORBS);
    for (int i = 0; i < baseOrbSim.slots; ++i) {
        baseOrbSim.orbs[i] = p.orbs[i];
        baseOrbSim.dark[i] = p.orbDarkEvoke[i];
    }
    baseOrbSim.focus = p.focus;
    baseOrbSim.artifact = p.artifact;
    baseOrbSim.electro = hasElectro;
    baseOrbSim.cables = hasCables;
    baseOrbSim.noBlock = noBlock;
    baseOrbSim.monCount = std::min<int>(bc.monsters.monsterCount, 5);
    for (int t = 0; t < baseOrbSim.monCount; ++t) {
        const auto &m = bc.monsters.arr[t];
        const bool al = !m.isDeadOrEscaped();
        baseOrbSim.monAlive[t] = al;
        if (!al) continue;
        ++baseOrbSim.alive;
        baseOrbSim.monHp[t] = std::max(0, m.curHp);
        baseOrbSim.monBlock[t] = m.block;
        baseOrbSim.monInv[t] = m.hasStatusInternal(MonsterStatus::INVINCIBLE)
                                   ? m.getStatusInternal(MonsterStatus::INVINCIBLE) : 999999;
        baseOrbSim.monLockOn[t] = m.hasStatusInternal(MonsterStatus::LOCK_ON);
        baseOrbSim.monIntangible[t] = m.hasStatusInternal(MonsterStatus::INTANGIBLE);
    }

    int baseHandBurn = 0, regretCount = 0, painCount = 0;
    for (int h = 0; h < bc.cards.cardsInHand && h < 10; ++h) {
        const auto &c = bc.cards.hand[h];
        if (c.id == CardId::BURN) baseHandBurn += c.upgraded ? 4 : 2;
        else if (c.id == CardId::REGRET) ++regretCount;
        else if (c.id == CardId::PAIN) ++painCount;
    }
    const int combustLoss = p.hasStatusRuntime(PlayerStatus::COMBUST) ? p.combustHpLoss : 0;

    auto predictEndTurn = [&](int immBlock, int orbEotBlock, int extraBuffers, std::uint8_t killedMask,
                              std::uint8_t weakAddedMask, int selfHpLoss, bool cardPlayed,
                              int handDelta, int burnRemoved) -> int {
        if (unknownIntent) return -1;
        int curBlock = p.block + (noBlock ? 0 : std::max(0, immBlock));
        int buffers = baseBuffers + extraBuffers;
        int totalLoss = 0;
        if (selfHpLoss > 0) {
            int sl = selfHpLoss;
            if (buffers > 0) { --buffers; sl = 0; }
            else if (hasRod) sl = std::max(0, sl - 1);
            totalLoss += sl;
        }
        if (cardPlayed && painCount > 0) {
            for (int k = 0; k < painCount; ++k) {
                int sl = 1;
                if (buffers > 0) { --buffers; sl = 0; }
                else if (hasRod) sl = 0;
                totalLoss += sl;
            }
        }
        if (cardPlayed && beatOfDeath > 0) {
            int bd = intangible ? 1 : beatOfDeath;
            const int absb = std::min(curBlock, bd);
            curBlock -= absb;
            bd -= absb;
            if (bd > 0) {
                if (buffers > 0) { --buffers; bd = 0; }
                else if (hasRod) bd = std::max(0, bd - 1);
                totalLoss += bd;
            }
        }
        if (!noBlock) {
            if (hasOrichalcum && curBlock == 0) curBlock += 6;
            curBlock += nonOrbEotBlock + orbEotBlock;
        }
        // End-of-turn Burn / Regret / Combust
        const int eotBurn = std::max(0, baseHandBurn - burnRemoved);
        if (eotBurn > 0) {
            int b = eotBurn;
            const int absb = std::min(curBlock, b);
            curBlock -= absb;
            b -= absb;
            if (b > 0) {
                if (buffers > 0) { --buffers; b = 0; }
                else if (hasRod) b = std::max(0, b - 1);
                totalLoss += b;
            }
        }
        if (regretCount > 0) {
            const int remHand = std::max(0, bc.cards.cardsInHand + handDelta);
            int reg = regretCount * remHand;
            if (hasRod) reg = std::max(0, reg - regretCount);
            totalLoss += reg;
        }
        if (combustLoss > 0) {
            int cl = combustLoss;
            if (hasRod) cl = std::max(0, cl - 1);
            totalLoss += cl;
        }
        for (int t = 0; t < bc.monsters.monsterCount && t < 5; ++t) {
            if (killedMask & (1U << t)) continue;
            if (monHits[t] <= 0) continue;
            int perHit = monPerHit[t];
            if ((weakAddedMask & (1U << t)) && !monAlreadyWeak[t]) {
                perHit = hasKrane ? (perHit * 60) / 100 : (perHit * 75) / 100;
            }
            if (intangible && perHit > 1) perHit = 1;
            for (int k = 0; k < monHits[t]; ++k) {
                int dmg = perHit;
                const int absb = std::min(curBlock, dmg);
                curBlock -= absb;
                dmg -= absb;
                if (dmg > 0) {
                    if (hasTorii && dmg >= 2 && dmg <= 5) dmg = 1;
                    if (buffers > 0) { --buffers; dmg = 0; }
                    else if (hasRod) dmg = std::max(0, dmg - 1);
                    totalLoss += dmg;
                }
            }
        }
        return totalLoss;
    };

    // Count strikes in combat for Perfected Strike (lazy once if needed)
    int strikeCount = -1;
    auto getStrikeCount = [&]() -> int {
        if (strikeCount >= 0) return strikeCount;
        strikeCount = 0;
        for (int i = 0; i < bc.cards.cardsInHand; ++i) strikeCount += bc.cards.hand[i].isStrikeCard();
        for (const auto &c : bc.cards.drawPile) strikeCount += c.isStrikeCard();
        for (const auto &c : bc.cards.discardPile) strikeCount += c.isStrikeCard();
        return strikeCount;
    };

    const int rageAmt = p.hasStatusRuntime(PlayerStatus::RAGE) ? p.getStatusRuntime(PlayerStatus::RAGE) : 0;
    const int afterImageAmt = p.hasStatusRuntime(PlayerStatus::AFTER_IMAGE) ? p.getStatusRuntime(PlayerStatus::AFTER_IMAGE) : 0;
    const int fnpAmt = p.hasStatusRuntime(PlayerStatus::FEEL_NO_PAIN) ? p.getStatusRuntime(PlayerStatus::FEEL_NO_PAIN) : 0;
    const int stormAmt = p.stormAmount;
    const int heatsinkAmt = p.heatsinkAmount;
    const bool fanReady = p.hasRelicRuntime(RelicId::ORNAMENTAL_FAN) && (p.attacksPlayedThisTurn % 3 == 2);
    const bool echoReady = p.hasStatusRuntime(PlayerStatus::ECHO_FORM) &&
                           (p.echoFormCardsDoubled < p.getStatusRuntime(PlayerStatus::ECHO_FORM));
    const bool hasChemX = p.hasRelicRuntime(RelicId::CHEMICAL_X);
    const bool hasNecro = p.hasRelicRuntime(RelicId::NECRONOMICON) && !p.haveUsedNecronomiconThisTurn;
    const int doubleTap = p.hasStatusRuntime(PlayerStatus::DOUBLE_TAP) ? p.getStatusRuntime(PlayerStatus::DOUBLE_TAP) : 0;
    const int burstAmt = p.hasStatusRuntime(PlayerStatus::BURST) ? p.getStatusRuntime(PlayerStatus::BURST) : 0;
    const int dupAmt = p.hasStatusRuntime(PlayerStatus::DUPLICATION) ? p.getStatusRuntime(PlayerStatus::DUPLICATION) : 0;

    auto applyCardOrbEffect = [&](OrbSim &sim, CardId cardId, bool up, int &extraEnergy, int &extraDraw) {
        switch (cardId) {
            case CardId::ZAP:
            case CardId::BALL_LIGHTNING:
                sim.channel(Orb::LIGHTNING, bc.monsters);
                break;
            case CardId::COLD_SNAP:
            case CardId::COOLHEADED:
                sim.channel(Orb::FROST, bc.monsters);
                break;
            case CardId::GLACIER:
                sim.channel(Orb::FROST, bc.monsters);
                sim.channel(Orb::FROST, bc.monsters);
                break;
            case CardId::CHILL: {
                const int n = sim.alive;
                for (int k = 0; k < n; ++k) sim.channel(Orb::FROST, bc.monsters);
                break;
            }
            case CardId::DOOM_AND_GLOOM:
                sim.channel(Orb::DARK, bc.monsters);
                break;
            case CardId::DARKNESS:
                sim.channel(Orb::DARK, bc.monsters);
                if (up) sim.darkImpulse();
                break;
            case CardId::FUSION:
                sim.channel(Orb::FUSION, bc.monsters);
                break;
            case CardId::METEOR_STRIKE:
                for (int k = 0; k < 3; ++k) sim.channel(Orb::FUSION, bc.monsters);
                break;
            case CardId::RAINBOW:
                sim.channel(Orb::LIGHTNING, bc.monsters);
                sim.channel(Orb::FROST, bc.monsters);
                sim.channel(Orb::DARK, bc.monsters);
                break;
            case CardId::TEMPEST: {
                const int n = std::max(0, p.energy + (hasChemX ? 2 : 0) + (up ? 1 : 0));
                for (int k = 0; k < n; ++k) sim.channel(Orb::LIGHTNING, bc.monsters);
                break;
            }
            case CardId::ELECTRODYNAMICS:
                sim.electro = true;
                for (int k = 0; k < (up ? 3 : 2); ++k) sim.channel(Orb::LIGHTNING, bc.monsters);
                break;
            case CardId::DUALCAST:
                sim.evokeSlot0(false, bc.monsters);
                sim.evokeSlot0(true, bc.monsters);
                break;
            case CardId::MULTI_CAST: {
                const int n = std::max(0, p.energy + (hasChemX ? 2 : 0) + (up ? 1 : 0));
                if (n > 0 && sim.slots > 0 && sim.orbs[0] != Orb::EMPTY) {
                    for (int k = 0; k < n - 1; ++k) sim.evokeSlot0(false, bc.monsters);
                    sim.evokeSlot0(true, bc.monsters);
                }
                break;
            }
            case CardId::RECURSION:
                if (sim.slots > 0 && sim.orbs[0] != Orb::EMPTY) {
                    const Orb savedOrb = sim.orbs[0];
                    const int savedDark = sim.dark[0];
                    sim.evokeSlot0(true, bc.monsters);
                    sim.channel(savedOrb, bc.monsters, savedDark);
                }
                break;
            case CardId::FISSION: {
                const int n = sim.filledCount();
                extraEnergy += n;
                extraDraw += n;
                if (up) {
                    for (int k = 0; k < n; ++k) sim.evokeSlot0(true, bc.monsters);
                } else {
                    for (int k = 0; k < sim.slots; ++k) { sim.orbs[k] = Orb::EMPTY; sim.dark[k] = 0; }
                }
                break;
            }
            case CardId::DEFRAGMENT:
                sim.addFocus(up ? 2 : 1, false);
                break;
            case CardId::BIASED_COGNITION:
                sim.addFocus(up ? 5 : 4, false);
                break;
            case CardId::CONSUME:
                sim.addFocus(up ? 3 : 2, false);
                sim.decreaseSlots(1);
                break;
            case CardId::REPROGRAM:
                sim.addFocus(up ? -2 : -1, true);
                break;
            case CardId::HYPERBEAM:
                sim.addFocus(-3, true);
                break;
            case CardId::CAPACITOR:
                sim.increaseSlots(up ? 3 : 2);
                break;
            case CardId::CHAOS:
                // Random orb: do not peek RNG, only simulate deterministic overflow evoke if slots are full.
                for (int k = 0; k < (up ? 2 : 1); ++k) {
                    if (sim.slots > 0 && sim.filledCount() == sim.slots) sim.evokeSlot0(true, bc.monsters);
                }
                break;
            default:
                break;
        }
    };

    for (int h = 0; h < bc.cards.cardsInHand && h < 10; ++h) {
        const auto &card = bc.cards.hand[h];
        const int cid = static_cast<int>(card.id);
        const int up = card.upgraded ? 1 : 0;
        const auto type = card.getType();
        const auto &facts = cardFacts[up][cid];
        // CardFacts column indices: 0=hits, 1=aoe, 2=random_target, 3=block, 4=draw, 5=energy, 6=lose_hp, 33=enemy_Weak
        const bool isAoe = facts[1] != 0;
        const bool isRandom = facts[2] != 0;

        int plays = 1;
        if (dupAmt > 0 || echoReady) ++plays;
        else if (type == CardType::ATTACK && doubleTap > 0) ++plays;
        else if (type == CardType::SKILL && burstAmt > 0) ++plays;
        if (type == CardType::ATTACK && hasNecro && !card.isFreeToPlay(bc)) {
            const int effCost = card.isXCost() ? p.energy : card.costForTurn;
            if (effCost >= 2) ++plays;
        }

        int baseDmg = getBaseDamage(card.id, card.upgraded);
        int hits = facts[0] > 0 ? static_cast<int>(facts[0]) : (baseDmg > 0 ? 1 : 0);
        int extraStr = 0;
        switch (card.id) {
            case CardId::BODY_SLAM: baseDmg = p.block; hits = 1; break;
            case CardId::HEAVY_BLADE: extraStr = (up ? 4 : 2) * p.strength; break;
            case CardId::PERFECTED_STRIKE: baseDmg = 6 + (up ? 3 : 2) * getStrikeCount(); hits = 1; break;
            case CardId::RAMPAGE: baseDmg = 8 + card.specialData; hits = 1; break;
            case CardId::SEARING_BLOW: {
                const int n = card.getUpgradeCount();
                baseDmg = 12 + n * (n + 7) / 2;
                hits = 1;
                break;
            }
            case CardId::WHIRLWIND:
            case CardId::SKEWER:
                hits = std::max(0, p.energy + (hasChemX ? 2 : 0));
                break;
            case CardId::FIEND_FIRE:
                hits = std::max(0, bc.cards.cardsInHand - 1);
                break;
            case CardId::PUMMEL: hits = up ? 5 : 4; break;
            case CardId::SWORD_BOOMERANG: hits = up ? 4 : 3; break;
            case CardId::TWIN_STRIKE: hits = 2; break;
            case CardId::BOWLING_BASH: hits = std::max(1, aliveCount); break;
            case CardId::FINISHER: hits = std::max(0, static_cast<int>(p.attacksPlayedThisTurn)); break;
            case CardId::BARRAGE: hits = p.filledOrbCount(); break;
            case CardId::THUNDER_STRIKE: hits = std::max(0, static_cast<int>(p.lightningChanneledThisCombat)); break;
            case CardId::BLIZZARD: baseDmg = p.frostChanneledThisCombat * (up ? 3 : 2); hits = 1; break;
            case CardId::MIND_BLAST: baseDmg = static_cast<int>(bc.cards.drawPile.size()); hits = 1; break;
            case CardId::CLAW:
            case CardId::GLASS_KNIFE:
            case CardId::RITUAL_DAGGER:
                baseDmg = std::max(0, baseDmg + card.specialData);
                hits = 1;
                break;
            default: break;
        }

        int baseBlock = facts[3] > 0 ? static_cast<int>(facts[3]) : 0;
        int cardBlock = baseBlock > 0 ? bc.calculateCardBlock(baseBlock) * plays : 0;
        switch (card.id) {
            case CardId::ENTRENCH:
                cardBlock = p.block * ((1 << plays) - 1);
                break;
            case CardId::REINFORCED_BODY:
                cardBlock = bc.calculateCardBlock(up ? 9 : 7) * std::max(0, p.energy + (hasChemX ? 2 : 0)) * plays;
                break;
            case CardId::GENETIC_ALGORITHM:
                cardBlock = bc.calculateCardBlock(std::max(0, static_cast<int>(card.specialData))) * plays;
                break;
            case CardId::STEAM_BARRIER: {
                int sb = 0;
                for (int pl = 0; pl < plays; ++pl) {
                    sb += std::max(0, bc.calculateCardBlock((up ? 8 : 6) - card.specialData - pl));
                }
                cardBlock = sb;
                break;
            }
            case CardId::STACK:
                cardBlock = bc.calculateCardBlock(static_cast<int>(bc.cards.discardPile.size()) + (up ? 3 : 0)) * plays;
                break;
            case CardId::SECOND_WIND: {
                int nonAtk = 0;
                for (int k = 0; k < bc.cards.cardsInHand; ++k) {
                    if (k != h && bc.cards.hand[k].getType() != CardType::ATTACK) ++nonAtk;
                }
                cardBlock = bc.calculateCardBlock(up ? 7 : 5) * nonAtk + fnpAmt * nonAtk;
                break;
            }
            case CardId::AUTO_SHIELDS:
                cardBlock = p.block == 0 ? bc.calculateCardBlock(up ? 15 : 11) : 0;
                break;
            case CardId::HALT:
                cardBlock = bc.calculateCardBlock(up ? 4 : 3) * plays;
                if (p.stance == Stance::WRATH) cardBlock += bc.calculateCardBlock(up ? 14 : 9) * plays;
                break;
            case CardId::SPIRIT_SHIELD:
                cardBlock = bc.calculateCardBlock((up ? 4 : 3) * std::max(0, bc.cards.cardsInHand - 1)) * plays;
                break;
            default: break;
        }
        int riderBlock = afterImageAmt;
        if (type == CardType::ATTACK) {
            riderBlock += rageAmt * plays;
            if (fanReady) riderBlock += 4;
        }
        if (fnpAmt > 0) {
            if (card.doesExhaust()) riderBlock += fnpAmt;
            if (card.id == CardId::FIEND_FIRE) riderBlock += fnpAmt * std::max(0, bc.cards.cardsInHand - 1);
        }
        const int baseTotalBlock = noBlock ? 0 : (cardBlock + riderBlock);
        const int extraBuffers = (card.id == CardId::BUFFER) ? ((up ? 2 : 1) * plays) : 0;

        const int selfLoss = std::max(0, static_cast<int>(facts[6])) * plays;
        int baseEnergyGain = std::max(0, static_cast<int>(facts[5])) * plays;
        int baseDraw = std::max(0, static_cast<int>(facts[4])) * plays;
        if (type == CardType::POWER && heatsinkAmt > 0) baseDraw += heatsinkAmt * plays;
        if (card.id == CardId::COMPILE_DRIVER) baseDraw += baseOrbSim.distinctTypes() * plays;
        else if (card.id == CardId::FTL && p.cardsPlayedThisTurn < (up ? 4 : 3)) baseDraw += plays;
        else if (card.id == CardId::AGGREGATE) baseEnergyGain += (static_cast<int>(bc.cards.drawPile.size()) / (up ? 3 : 4)) * plays;
        else if (card.id == CardId::DOUBLE_ENERGY) {
            const int effCost = card.isFreeToPlay(bc) ? 0 : std::max(0, static_cast<int>(card.costForTurn));
            int curE = std::max(0, p.energy - effCost);
            for (int pl = 0; pl < plays; ++pl) { baseEnergyGain += curE; curE *= 2; }
        }
        const bool appliesWeak = facts[33] > 0;
        const int burnRemoved = (card.id == CardId::FIEND_FIRE) ? baseHandBurn : 0;

        if (card.requiresTarget()) {
            for (int t = 0; t < bc.monsters.monsterCount && t < 5; ++t) {
                const int action = ACT_PLAY + 5 * h + t;
                if (!valid[action]) continue;
                const auto &m = bc.monsters.arr[t];
                OrbSim sim = baseOrbSim;
                int tHits = hits;
                if (card.id == CardId::BANE && m.hasStatusInternal(MonsterStatus::POISON)) tHits = 2;
                int singleHit = 0, hpLoss = 0, kills = 0;
                int energyGain = baseEnergyGain;
                int drawGain = baseDraw;
                if (card.id == CardId::DROPKICK && m.hasStatusInternal(MonsterStatus::VULNERABLE)) {
                    energyGain += plays; drawGain += plays;
                } else if (card.id == CardId::HEEL_HOOK && m.hasStatusInternal(MonsterStatus::WEAK)) {
                    energyGain += plays; drawGain += plays;
                }
                for (int pl = 0; pl < plays; ++pl) {
                    if (card.id == CardId::MELTER && t < sim.monCount) sim.monBlock[t] = 0;
                    if (baseDmg > 0 && tHits > 0) {
                        singleHit = bc.calculateCardDamage(card, t, baseDmg + extraStr);
                        const int beforeKills = kills;
                        sim.applyDirectHits(t, singleHit, tHits, type == CardType::ATTACK, hasBoot, hpLoss, kills);
                        if (card.id == CardId::SUNDER && kills > beforeKills) energyGain += 3;
                    }
                    if (card.id == CardId::BULLSEYE) sim.lockOnAddedMask |= static_cast<std::uint8_t>(1U << t);
                    applyCardOrbEffect(sim, card.id, up != 0, energyGain, drawGain);
                }
                if (type == CardType::POWER && stormAmt > 0) {
                    for (int s = 0; s < stormAmt * plays; ++s) sim.channel(Orb::LIGHTNING, bc.monsters);
                }
                const int totalBlock = noBlock ? 0 : (baseTotalBlock + sim.extraBlock);
                energyGain += sim.extraEnergy;
                const int totalHpLoss = hpLoss + sim.extraDmgTotal;
                const int totalHits = (baseDmg > 0 && tHits > 0 ? tHits * plays : 0) + sim.extraHits;
                const int totalKills = kills + sim.extraKills;
                const int bestSingle = std::max(singleHit, sim.maxOrbHit);
                const int orbEotBlock = sim.endOfTurnOrbs(bc.monsters);
                const bool weakOnTarget = (appliesWeak && card.id != CardId::GO_FOR_THE_EYES)
                                          || (card.id == CardId::GO_FOR_THE_EYES && monHits[t] > 0);
                const std::uint8_t weakMask = weakOnTarget ? static_cast<std::uint8_t>(1U << t) : 0;
                const int eotLoss = predictEndTurn(totalBlock, orbEotBlock, extraBuffers, sim.killedMask,
                                                   weakMask, selfLoss, true, -1, burnRemoved);
                auto *pv = out + action * ACTION_PREVIEW_W;
                pv[0] = 1.0f;
                pv[1] = static_cast<float>(bestSingle);
                pv[2] = static_cast<float>(totalHits);
                pv[3] = static_cast<float>(totalHpLoss);
                pv[4] = static_cast<float>(totalKills);
                pv[5] = static_cast<float>(totalBlock);
                pv[6] = static_cast<float>(selfLoss);
                pv[7] = static_cast<float>(energyGain);
                pv[8] = static_cast<float>(drawGain);
                if (eotLoss >= 0) {
                    pv[9] = static_cast<float>(eotLoss);
                    pv[10] = static_cast<float>(std::max(0, p.curHp - eotLoss));
                }
            }
        } else {
            const int action = ACT_PLAY + 5 * h;
            if (!valid[action]) continue;
            OrbSim sim = baseOrbSim;
            int maxSingleHit = 0, totalHpLoss = 0, kills = 0;
            int energyGain = baseEnergyGain;
            int drawGain = baseDraw;
            std::uint8_t weakMask = 0;
            if (appliesWeak && isAoe) {
                for (int t = 0; t < bc.monsters.monsterCount && t < 5; ++t) {
                    if (!bc.monsters.arr[t].isDeadOrEscaped()) weakMask |= static_cast<std::uint8_t>(1U << t);
                }
            }
            for (int pl = 0; pl < plays; ++pl) {
                if (baseDmg > 0 && hits > 0) {
                    if (isAoe || (isRandom && sim.alive == 1)) {
                        for (int t = 0; t < sim.monCount; ++t) {
                            if (!sim.monAlive[t] || !bc.monsters.arr[t].isTargetable()) continue;
                            const int sh = bc.calculateCardDamage(card, t, baseDmg + extraStr);
                            maxSingleHit = std::max(maxSingleHit, sh);
                            sim.applyDirectHits(t, sh, hits, type == CardType::ATTACK, hasBoot, totalHpLoss, kills);
                        }
                    } else if (isRandom && sim.alive > 1) {
                        // Expected damage across targetable enemies; conservative kills = 0.
                        float expSum = 0.0f;
                        int nTgt = 0;
                        for (int t = 0; t < sim.monCount; ++t) {
                            if (!sim.monAlive[t] || !bc.monsters.arr[t].isTargetable()) continue;
                            const int sh = bc.calculateCardDamage(card, t, baseDmg + extraStr);
                            maxSingleHit = std::max(maxSingleHit, sh);
                            expSum += static_cast<float>(sh);
                            ++nTgt;
                        }
                        if (nTgt > 0) totalHpLoss += static_cast<int>((expSum / nTgt) * hits);
                    }
                }
                applyCardOrbEffect(sim, card.id, up != 0, energyGain, drawGain);
            }
            if (type == CardType::POWER && stormAmt > 0) {
                for (int s = 0; s < stormAmt * plays; ++s) sim.channel(Orb::LIGHTNING, bc.monsters);
            }
            const int totalBlock = noBlock ? 0 : (baseTotalBlock + sim.extraBlock);
            energyGain += sim.extraEnergy;
            totalHpLoss += sim.extraDmgTotal;
            const int totalHits = (baseDmg > 0 && hits > 0 ? hits * plays : 0) + sim.extraHits;
            const int totalKills = kills + sim.extraKills;
            maxSingleHit = std::max(maxSingleHit, sim.maxOrbHit);
            const int orbEotBlock = sim.endOfTurnOrbs(bc.monsters);
            const int eotLoss = predictEndTurn(totalBlock, orbEotBlock, extraBuffers, sim.killedMask,
                                               weakMask, selfLoss, true, -1, burnRemoved);
            auto *pv = out + action * ACTION_PREVIEW_W;
            pv[0] = 1.0f;
            pv[1] = static_cast<float>(maxSingleHit);
            pv[2] = static_cast<float>(totalHits);
            pv[3] = static_cast<float>(totalHpLoss);
            pv[4] = static_cast<float>(totalKills);
            pv[5] = static_cast<float>(totalBlock);
            pv[6] = static_cast<float>(selfLoss);
            pv[7] = static_cast<float>(energyGain);
            pv[8] = static_cast<float>(drawGain);
            if (eotLoss >= 0) {
                pv[9] = static_cast<float>(eotLoss);
                pv[10] = static_cast<float>(std::max(0, p.curHp - eotLoss));
            }
        }
    }

    // Combat potion previews (Fire, Explosive, Block, Energy, Swift, Weak, Focus, Capacity, Essence of Darkness)
    const int bark = p.hasRelicRuntime(RelicId::SACRED_BARK) ? 2 : 1;
    for (int s = 0; s < bc.potionCapacity && s < 5; ++s) {
        const auto pot = bc.potions[s];
        if (pot == Potion::EMPTY_POTION_SLOT || pot == Potion::INVALID) continue;
        if (pot == Potion::FIRE_POTION || pot == Potion::WEAK_POTION) {
            for (int t = 0; t < bc.monsters.monsterCount && t < 5; ++t) {
                const int action = ACT_POTION + 5 * s + t;
                if (!valid[action]) continue;
                OrbSim sim = baseOrbSim;
                int dmg = (pot == Potion::FIRE_POTION) ? (20 * bark) : 0;
                int hpLoss = 0, kills = 0;
                if (dmg > 0) sim.applyDirectHits(t, dmg, 1, false, hasBoot, hpLoss, kills);
                const int orbEotBlock = sim.endOfTurnOrbs(bc.monsters);
                const std::uint8_t wMask = (pot == Potion::WEAK_POTION) ? static_cast<std::uint8_t>(1U << t) : 0;
                const int eotLoss = predictEndTurn(0, orbEotBlock, 0, sim.killedMask, wMask, 0, false, 0, 0);
                auto *pv = out + action * ACTION_PREVIEW_W;
                pv[0] = 1.0f;
                pv[1] = static_cast<float>(dmg);
                pv[2] = dmg > 0 ? 1.0f : 0.0f;
                pv[3] = static_cast<float>(hpLoss);
                pv[4] = static_cast<float>(kills);
                if (eotLoss >= 0) {
                    pv[9] = static_cast<float>(eotLoss);
                    pv[10] = static_cast<float>(std::max(0, p.curHp - eotLoss));
                }
            }
        } else {
            const int action = ACT_POTION + 5 * s;
            if (!valid[action]) continue;
            OrbSim sim = baseOrbSim;
            int dmg = 0, hpLoss = 0, kills = 0, pBlock = 0, pEnergy = 0, pDraw = 0;
            if (pot == Potion::EXPLOSIVE_POTION) {
                dmg = 10 * bark;
                for (int t = 0; t < sim.monCount; ++t) {
                    if (!sim.monAlive[t] || !bc.monsters.arr[t].isTargetable()) continue;
                    sim.applyDirectHits(t, dmg, 1, false, hasBoot, hpLoss, kills);
                }
            } else if (pot == Potion::BLOCK_POTION) {
                pBlock = noBlock ? 0 : 12 * bark;
            } else if (pot == Potion::ENERGY_POTION) {
                pEnergy = 2 * bark;
            } else if (pot == Potion::SWIFT_POTION) {
                pDraw = 3 * bark;
            } else if (pot == Potion::FOCUS_POTION) {
                sim.addFocus(2 * bark, false);
            } else if (pot == Potion::POTION_OF_CAPACITY) {
                sim.increaseSlots(2 * bark);
            } else if (pot == Potion::ESSENCE_OF_DARKNESS) {
                const int origSlots = sim.slots;
                for (int i = 0; i < origSlots; ++i) {
                    for (int j = 0; j < bark; ++j) sim.channel(Orb::DARK, bc.monsters);
                }
            } else {
                continue;
            }
            const int totalBlock = noBlock ? 0 : (pBlock + sim.extraBlock);
            pEnergy += sim.extraEnergy;
            hpLoss += sim.extraDmgTotal;
            kills += sim.extraKills;
            const int bestSingle = std::max(dmg, sim.maxOrbHit);
            const int totalHits = (dmg > 0 ? 1 : 0) + sim.extraHits;
            const int orbEotBlock = sim.endOfTurnOrbs(bc.monsters);
            const int eotLoss = predictEndTurn(totalBlock, orbEotBlock, 0, sim.killedMask, 0, 0, false, 0, 0);
            auto *pv = out + action * ACTION_PREVIEW_W;
            pv[0] = 1.0f;
            pv[1] = static_cast<float>(bestSingle);
            pv[2] = static_cast<float>(totalHits);
            pv[3] = static_cast<float>(hpLoss);
            pv[4] = static_cast<float>(kills);
            pv[5] = static_cast<float>(totalBlock);
            pv[7] = static_cast<float>(pEnergy);
            pv[8] = static_cast<float>(pDraw);
            if (eotLoss >= 0) {
                pv[9] = static_cast<float>(eotLoss);
                pv[10] = static_cast<float>(std::max(0, p.curHp - eotLoss));
            }
        }
    }

    if (!valid[ACT_END_TURN]) return;
    OrbSim endSim = baseOrbSim;
    const int endOrbBlock = endSim.endOfTurnOrbs(bc.monsters);
    const int baseEot = predictEndTurn(0, endOrbBlock, 0, endSim.killedMask, 0, 0, false, 0, 0);
    if (baseEot < 0) return;
    auto *preview = out + ACT_END_TURN * ACTION_PREVIEW_W;
    preview[0] = 1.0f;
    preview[9] = static_cast<float>(baseEot);
    preview[10] = static_cast<float>(std::max(0, p.curHp - baseEot));
}

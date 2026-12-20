#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <deque>
#include <random>
#include <string>
#include <stdexcept>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "constants/CardFacts.h"
#include "constants/Cards.h"
#include "constants/Events.h"
#include "constants/MonsterEncounters.h"
#include "constants/MonsterIds.h"
#include "constants/MonsterIntents.h"
#include "constants/Potions.h"
#include "constants/RelicPotionFacts.h"
#include "constants/Relics.h"
#include "constants/Rooms.h"
#include "env/Env.h"
#include "game/Game.h"
#include "sim/search/Action.h"

namespace py = pybind11;
using namespace sts;
using namespace sts::env;

namespace {

const char *const sourceNames[] = {"other", "neow", "event", "reward", "shop", "rest", "combat", "boss_chest",
                                   "treasure"};

std::string cardName(CardId id, bool upgraded) {
    return std::string(cardNames[static_cast<int>(id)]) + (upgraded ? "+" : "");
}

const char *eventName(Event e) { return e == Event::INVALID ? "" : eventGameNames[static_cast<int>(e)]; }

py::dict deckEvent(const DeckEvent &d) {
    py::dict o;
    o["floor"] = d.floor; o["act"] = d.act; o["card"] = cardName(d.card, false); o["upgraded"] = d.upgraded;
    o["source"] = sourceNames[static_cast<int>(d.source)]; o["event"] = eventName(d.event);
    return o;
}

// The run so far (or the finished run): the episode log plus the state it ended in.
// Character from an int (CharacterClass value) or a name ("silent", "THE_SILENT", ...). Only the four characters.
CharacterClass toCharacter(const py::object &o) {
    if (!py::isinstance<py::str>(o) && py::hasattr(o, "__index__")) {   // int, numpy integers
        const int v = py::int_(o.attr("__index__")()).cast<int>();
        if (v < 0 || v >= static_cast<int>(CharacterClass::INVALID)) throw std::invalid_argument("character out of range");
        return static_cast<CharacterClass>(v);
    }
    std::string s = o.cast<std::string>();
    for (auto &ch : s) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    if (s.rfind("THE_", 0) == 0) s = s.substr(4);
    for (int i = 0; i < static_cast<int>(CharacterClass::INVALID); ++i) {
        if (s == characterClassEnumNames[i]) return static_cast<CharacterClass>(i);
    }
    throw std::invalid_argument("unknown character: " + o.cast<std::string>());
}

py::dict episodeDict(const Env &e) {
    const auto &ep = e.episode;
    const auto &gc = e.gc;
    py::dict o;
    o["seed"] = ep.seed;
    o["character"] = characterClassEnumNames[static_cast<int>(ep.character)];
    o["ascension"] = ep.ascension;
    o["final_act"] = ep.finalAct;
    if (!ep.startCards.empty()) {
        py::list start;
        for (const auto id : ep.startCards) start.append(static_cast<int>(id));
        o["start_cards"] = start;
    }
    if (ep.startThin) o["start_thin"] = true;
    static constexpr const char *const kCurrNames[] = {
        "standard", "random", "thin", "synergy_single", "synergy_pair"
    };
    o["start_curriculum"] = ep.startCurriculum;
    o["start_curriculum_name"] = kCurrNames[ep.startCurriculum < 5 ? ep.startCurriculum : 0];
    o["won"] = e.won();
    o["lost"] = gc.outcome == GameOutcome::PLAYER_LOSS;
    o["truncated"] = ep.truncated;
    o["stalled"] = e.stalled;
    o["steps"] = e.steps;
    o["floor"] = gc.floorNum;
    o["act"] = gc.act;
    o["hp"] = gc.curHp;
    o["max_hp"] = gc.maxHp;
    o["gold"] = gc.gold;
    o["potions_used"] = ep.potionsUsed;
    py::dict quality;   // play quality counters (estimates; docs/env.md)
    quality["end_turns"] = ep.endTurns;
    quality["end_turn_with_plays"] = ep.endTurnWithPlays;
    quality["missed_kill"] = ep.missedKill;
    quality["missed_lethal"] = ep.missedLethal;
    quality["vuln_after_attack"] = ep.vulnAfterAttack;
    o["quality"] = quality;
    py::list deck, relics, added, removed, upgraded, offers, relicEvents, floors;
    for (const auto &c : gc.deck.cards) deck.append(cardName(c.id, c.upgraded));
    for (const auto &r : gc.relics.relics) relics.append(relicNames[static_cast<int>(r.id)]);
    for (const auto &d : ep.added) added.append(deckEvent(d));
    for (const auto &d : ep.removed) removed.append(deckEvent(d));
    for (const auto &d : ep.upgraded) upgraded.append(deckEvent(d));
    for (const auto &of : ep.offers) {
        py::dict x;
        py::list cs;
        for (int k = 0; k < of.count; ++k) cs.append(cardName(of.cards[k], of.upgraded[k]));
        x["floor"] = of.floor; x["act"] = of.act; x["cards"] = cs;
        x["picked"] = of.picked >= 0 ? py::object(py::str(cardName(of.cards[of.picked], of.upgraded[of.picked])))
                                     : py::object(py::none());
        offers.append(x);
    }
    for (const auto &r : ep.relics) {
        py::dict x;
        x["floor"] = r.floor; x["relic"] = relicNames[static_cast<int>(r.relic)];
        x["source"] = sourceNames[static_cast<int>(r.source)];
        relicEvents.append(x);
    }
    for (const auto &f : ep.floors) {
        py::dict x;
        x["floor"] = f.floor; x["act"] = f.act; x["room"] = roomStrings[static_cast<int>(f.room)];
        x["event"] = eventName(f.event);
        x["fought"] = f.fought;
        if (f.fought) {
            x["encounter"] = monsterEncounterStrings[static_cast<int>(f.encounter)];
            x["hp_before"] = f.hpBefore; x["hp_after"] = f.hpAfter; x["max_hp"] = f.maxHp; x["turns"] = f.turns;
        }
        floors.append(x);
    }
    o["deck"] = deck; o["relics"] = relics; o["cards_added"] = added; o["cards_removed"] = removed;
    o["upgrades"] = upgraded; o["card_offers"] = offers; o["relics_gained"] = relicEvents; o["path"] = floors;
    if (o["lost"].cast<bool>() && !ep.floors.empty()) {
        const auto &f = ep.floors.back();
        py::dict death;
        death["floor"] = f.floor; death["act"] = f.act; death["room"] = roomStrings[static_cast<int>(f.room)];
        death["encounter"] = f.fought ? monsterEncounterStrings[static_cast<int>(f.encounter)] : "";
        death["event"] = eventName(f.event);
        o["death"] = death;
    } else {
        o["death"] = py::none();
    }
    o["actions"] = ep.actions;
    return o;
}

// 1-D array shape. (py::array_t(n) with a plain int picks the (count, ptr) overload, which gives stride 0: every
// index aliases one element.)
std::vector<py::ssize_t> shape1(int n) { return {n}; }

// A batch of envs stepped together. A slot that ends (game over, or max_steps env steps: truncated) keeps its last
// observation in final_obs, is reset at once with the next seed of its own sequence (seed_i, seed_i + n, ...), and
// its finished run is kept for pop_episodes(). Results do not depend on the thread count (one thread per slot per call).
struct VecEnv {
    int n, asc, threads;
    std::int64_t maxSteps;
    bool finalAct, record;
    double startShare;   // Env::randomStartCards: share of runs with extra cards, and at most how many
    int startMax;
    double thinShare;    // Env::randomStartThin: a further share of runs that start thin
    double synergyStartShare;  // Env::sampleStartCurriculum: curated synergy pair/single starts
    std::vector<CharacterClass> chars;   // per slot, kept across that slot's resets
    std::vector<Env> envs;
    std::vector<std::uint64_t> nextSeed;
    std::vector<std::vector<Env>> finished;   // per slot, ended runs not yet popped
    py::array_t<float> obs, finalObs;
    static constexpr int CRITIC_VERSION = 3;
    static constexpr int CRITIC_DRAW = 2 * MAX_PILE;
    static constexpr int CRITIC_MOVES = 5;
    static constexpr int CRITIC_ENCOUNTERS = 16 + 10 + 2;
    static constexpr int CRITIC_EVENT_POOL = std::size(eventGameNames);
    static constexpr int CRITIC_RELIC_POOL = std::size(relicNames);
    static constexpr int CRITIC_W = CRITIC_DRAW + CRITIC_MOVES + CRITIC_ENCOUNTERS
                                   + 3 * CRITIC_EVENT_POOL + 5 * CRITIC_RELIC_POOL;
    std::vector<std::int16_t> finalCritic;
    py::array_t<std::uint8_t> finalCriticMask;
    py::array_t<float> finalCriticPreviews;
    py::array_t<std::uint8_t> mask, terminated, truncated, won;
    py::array_t<std::int32_t> floor;
    py::array_t<std::uint64_t> seed;
    py::array_t<std::uint8_t> character;
    py::array_t<std::uint8_t> practice;
    int runSlots;
    int poolCapacity = 0;
    double practiceBossFraction = -1.0;
    double practiceMixFraction = 0.0;
    double practiceSynergyShare = 0.0;
    double practiceBankShare = 0.0;
    bool practiceBossChain = false;
    std::array<double, 4> practiceActWeights{};
    struct PracticeDeckTemplate {
        std::vector<std::pair<CardId, int>> cards;
        std::vector<RelicId> relics;
    };
    std::vector<PracticeDeckTemplate> practiceDeckBank;
    struct PracticeSnapshot {
        std::shared_ptr<const GameContext> state;
        int attempts = 0;
        int wins = 0;
    };
    // Keep recent starts independently for each act and room tier.
    struct CriticMoveCache {
        std::uint64_t key = 0;
        bool valid = false;
        std::array<std::int16_t, CRITIC_MOVES> moves{};
    };
    mutable std::vector<CriticMoveCache> criticMoveCache;
    std::array<std::deque<std::shared_ptr<PracticeSnapshot>>, 12> combatPool;
    std::vector<std::shared_ptr<PracticeSnapshot>> activePractice, finishedPractice;

    // characters: None (all Ironclad), one character for every slot, or a list of n (any mix).
    VecEnv(int n, int asc, int threads, std::int64_t maxSteps, bool finalAct, bool record, const py::object &characters,
           double startShare, int startMax, double thinShare, bool loopCut = false, int stallTurns = 0,
           double synergyStartShare = 0.0)
        : n(n), asc(asc), threads(threads), maxSteps(maxSteps), finalAct(finalAct), record(record),
          startShare(startShare), startMax(startMax), thinShare(thinShare), synergyStartShare(synergyStartShare),
          chars(n, CharacterClass::IRONCLAD), envs(n), nextSeed(n), finished(n), obs({n, OBS_SIZE}),
          finalObs({n, OBS_SIZE}), mask({n, N_ACTIONS}), terminated(shape1(n)), truncated(shape1(n)), won(shape1(n)),
          floor(shape1(n)), seed(shape1(n)), character(shape1(n)), practice(shape1(n)), runSlots(n),
          criticMoveCache(n) {
        if (!std::isfinite(startShare) || !std::isfinite(thinShare) || !std::isfinite(synergyStartShare) ||
            startShare < 0.0 || thinShare < 0.0 || synergyStartShare < 0.0 ||
            startShare + thinShare + synergyStartShare > 1.0 + 1e-9) {
            throw std::invalid_argument("start_share, thin_share, synergy_start_share must be >= 0 with sum <= 1");
        }
        if (py::isinstance<py::list>(characters) || py::isinstance<py::tuple>(characters)) {
            const auto seq = characters.cast<py::sequence>();
            if (static_cast<int>(seq.size()) != n) throw std::invalid_argument("need one character per env");
            for (int i = 0; i < n; ++i) chars[i] = toCharacter(seq[i]);
        } else if (!characters.is_none()) {
            std::fill(chars.begin(), chars.end(), toCharacter(characters));
        }
        for (int i = 0; i < n; ++i) character.mutable_data()[i] = static_cast<std::uint8_t>(chars[i]);
        for (auto &e : envs) {
            e.record = record;
            e.loopCut = loopCut;
            e.stallTurns = stallTurns;
        }
    }

    void refresh(int i) {
        auto *m = mask.mutable_data(i, 0);
        envs[i].mask(m);
        envs[i].observe(obs.mutable_data(i, 0), m);
        floor.mutable_data()[i] = envs[i].gc.floorNum;
        seed.mutable_data()[i] = envs[i].episode.seed;
        practice.mutable_data()[i] = envs[i].practice;
    }

    void configurePractice(int fullRuns, int capacity) {
        if (fullRuns < 1 || fullRuns >= n || capacity < 1 || !record ||
            std::any_of(chars.begin(), chars.end(), [&](CharacterClass c) { return c != chars.front(); })) {
            throw std::invalid_argument("practice needs full-run and practice slots, a positive pool capacity, recording and one character");
        }
        runSlots = fullRuns;
        poolCapacity = capacity;
        practiceBossFraction = -1.0;
        practiceMixFraction = 0.0;
        practiceSynergyShare = 0.0;
        practiceBankShare = 0.0;
        practiceBossChain = false;
        for (int i = 0; i < n; ++i) envs[i].captureCombatStart = i < runSlots;
    }

    void configurePracticeSampling(double bossFraction, std::array<double, 4> actWeights) {
        if (!(bossFraction >= 0.0 && bossFraction <= 1.0) ||
            std::any_of(actWeights.begin(), actWeights.end(), [](double w) { return !std::isfinite(w) || w < 0; })) {
            throw std::invalid_argument("expected a Boss fraction in [0, 1] and finite nonnegative act weights");
        }
        const auto largest = *std::max_element(actWeights.begin(), actWeights.end());
        if (largest <= 0.0) throw std::invalid_argument("at least one act weight must be positive");
        for (auto &weight : actWeights) weight /= largest;
        practiceBossFraction = bossFraction;
        practiceActWeights = actWeights;
        activePractice.resize(n);
        finishedPractice.resize(n);
    }

    void configurePracticeMix(double mixFraction, double synergyShare, double bankShare = 0.0) {
        if (!std::isfinite(mixFraction) || !(mixFraction >= 0.0 && mixFraction <= 1.0) ||
            !std::isfinite(synergyShare) || !(synergyShare >= 0.0 && synergyShare <= 1.0) ||
            !std::isfinite(bankShare) || !(bankShare >= 0.0 && bankShare <= 1.0) ||
            synergyShare + bankShare > 1.0 + 1e-9) {
            throw std::invalid_argument("practice_mix_fraction, synergy_share, bank_share must be in [0, 1] with synergy_share + bank_share <= 1");
        }
        practiceMixFraction = mixFraction;
        practiceSynergyShare = synergyShare;
        practiceBankShare = bankShare;
    }

    void configurePracticeChain(bool enabled) { practiceBossChain = enabled; }

    static bool isSafeScreenlessRelic(RelicId r) {
        if (r == RelicId::INVALID) return false;
        switch (r) {
            case RelicId::ASTROLABE:
            case RelicId::BOTTLED_FLAME:
            case RelicId::BOTTLED_LIGHTNING:
            case RelicId::BOTTLED_TORNADO:
            case RelicId::CALLING_BELL:
            case RelicId::CAULDRON:
            case RelicId::DOLLYS_MIRROR:
            case RelicId::EMPTY_CAGE:
            case RelicId::NEOWS_LAMENT:
            case RelicId::ORRERY:
            case RelicId::PANDORAS_BOX:
            case RelicId::TINY_HOUSE:
            case RelicId::WAR_PAINT:
            case RelicId::WHETSTONE:
                return false;
            default:
                return true;
        }
    }

    void setPracticeDeckBank(
        const std::vector<std::pair<std::vector<std::pair<int, int>>, std::vector<int>>> &templates) {
        practiceDeckBank.clear();
        practiceDeckBank.reserve(templates.size());
        const int maxCard = static_cast<int>(std::size(cardNames));
        const int maxRelic = static_cast<int>(RelicId::INVALID);
        for (const auto &entry : templates) {
            PracticeDeckTemplate tpl;
            for (const auto &cu : entry.first) {
                if (cu.first <= 0 || cu.first >= maxCard) continue;
                tpl.cards.emplace_back(static_cast<CardId>(cu.first), std::max(0, std::min(cu.second, 20)));
            }
            if (tpl.cards.size() < 5) continue;
            for (const int rid : entry.second) {
                if (rid < 0 || rid >= maxRelic) continue;
                const auto r = static_cast<RelicId>(rid);
                if (isSafeScreenlessRelic(r)) tpl.relics.push_back(r);
            }
            practiceDeckBank.push_back(std::move(tpl));
        }
    }

    int practiceDeckBankSize() const { return static_cast<int>(practiceDeckBank.size()); }

    int practicePoolSize() const {
        int total = 0;
        for (const auto &bucket : combatPool) total += static_cast<int>(bucket.size());
        return total;
    }

    void collectCombatStarts() {
        for (int i = 0; i < runSlots; ++i) {
            auto snapshot = std::move(envs[i].combatStart);
            if (!snapshot || snapshot->act < 1 || snapshot->act > 4) continue;
            const int tier = snapshot->curRoom == Room::BOSS ? 2 : (snapshot->curRoom == Room::ELITE ? 1 : 0);
            auto &bucket = combatPool[(snapshot->act - 1) * 3 + tier];
            if (static_cast<int>(bucket.size()) == poolCapacity) bucket.pop_front();
            bucket.push_back(std::make_shared<PracticeSnapshot>(PracticeSnapshot{std::move(snapshot)}));
        }
    }

    static bool isBasicStrikeOrDefend(CardId id) {
        switch (id) {
            case CardId::STRIKE_RED:
            case CardId::DEFEND_RED:
            case CardId::STRIKE_GREEN:
            case CardId::DEFEND_GREEN:
            case CardId::STRIKE_BLUE:
            case CardId::DEFEND_BLUE:
            case CardId::STRIKE_PURPLE:
            case CardId::DEFEND_PURPLE:
                return true;
            default:
                return false;
        }
    }

    // Returns {cardsAdded, synergyGroup} where Ironclad groups are:
    //   0 = exhaust (40%), 1 = evolve (25%), 2 = barricade (25%), 3 = strength (10%).
    static std::pair<int, int> addSynergyPack(GameContext &state, CharacterClass cc, int act, std::mt19937_64 &rng) {
        const int target = act <= 1 ? 2 : (act == 2 ? 3 : 4);
        std::vector<CardId> guaranteed;
        std::vector<CardId> core;
        std::vector<CardId> support;
        int group = -1;
        if (cc == CharacterClass::IRONCLAD) {
            const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
            if (u < 0.40) {
                group = 0;  // Exhaust / Draw engine (40%)
                static constexpr std::array<std::array<CardId, 2>, 5> kPairs = {{
                    {CardId::CORRUPTION, CardId::FEEL_NO_PAIN},
                    {CardId::CORRUPTION, CardId::DARK_EMBRACE},
                    {CardId::DARK_EMBRACE, CardId::BURNING_PACT},
                    {CardId::DARK_EMBRACE, CardId::TRUE_GRIT},
                    {CardId::FEEL_NO_PAIN, CardId::SECOND_WIND},
                }};
                const auto &pair = kPairs[rng() % kPairs.size()];
                guaranteed.assign(pair.begin(), pair.end());
                core = {CardId::CORRUPTION, CardId::FEEL_NO_PAIN, CardId::DARK_EMBRACE,
                        CardId::BURNING_PACT, CardId::TRUE_GRIT, CardId::SECOND_WIND};
                support = {CardId::SHRUG_IT_OFF, CardId::POWER_THROUGH, CardId::IMPERVIOUS, CardId::FLAME_BARRIER};
            } else if (u < 0.65) {
                group = 1;  // Evolve / Status engine (25%)
                static constexpr std::array<std::array<CardId, 2>, 4> kPairs = {{
                    {CardId::EVOLVE, CardId::POWER_THROUGH},
                    {CardId::EVOLVE, CardId::RECKLESS_CHARGE},
                    {CardId::EVOLVE, CardId::WILD_STRIKE},
                    {CardId::POWER_THROUGH, CardId::SECOND_WIND},
                }};
                const auto &pair = kPairs[rng() % kPairs.size()];
                guaranteed.assign(pair.begin(), pair.end());
                core = {CardId::EVOLVE, CardId::POWER_THROUGH, CardId::SECOND_WIND,
                        CardId::RECKLESS_CHARGE, CardId::WILD_STRIKE, CardId::FIRE_BREATHING, CardId::IMMOLATE};
                support = {CardId::FEEL_NO_PAIN, CardId::DARK_EMBRACE, CardId::TRUE_GRIT,
                           CardId::BURNING_PACT, CardId::SHRUG_IT_OFF};
            } else if (u < 0.90) {
                group = 2;  // Barricade / Block scaling (25%)
                static constexpr std::array<std::array<CardId, 2>, 3> kPairs = {{
                    {CardId::BARRICADE, CardId::ENTRENCH},
                    {CardId::BARRICADE, CardId::BODY_SLAM},
                    {CardId::BARRICADE, CardId::IMPERVIOUS},
                }};
                const auto &pair = kPairs[rng() % kPairs.size()];
                guaranteed.assign(pair.begin(), pair.end());
                core = {CardId::ENTRENCH, CardId::BODY_SLAM, CardId::IMPERVIOUS,
                        CardId::SHRUG_IT_OFF, CardId::FLAME_BARRIER, CardId::POWER_THROUGH};
                support = {CardId::FEEL_NO_PAIN, CardId::SECOND_WIND, CardId::METALLICIZE};
            } else {
                group = 3;  // Strength + sustain (10%)
                static constexpr std::array<std::array<CardId, 2>, 3> kPairs = {{
                    {CardId::DEMON_FORM, CardId::REAPER},
                    {CardId::SPOT_WEAKNESS, CardId::REAPER},
                    {CardId::INFLAME, CardId::LIMIT_BREAK},
                }};
                const auto &pair = kPairs[rng() % kPairs.size()];
                guaranteed.assign(pair.begin(), pair.end());
                core = {CardId::INFLAME, CardId::SPOT_WEAKNESS, CardId::DEMON_FORM,
                        CardId::LIMIT_BREAK, CardId::REAPER, CardId::FEED, CardId::OFFERING};
                support = {CardId::SHRUG_IT_OFF, CardId::BATTLE_TRANCE, CardId::DISARM, CardId::SHOCKWAVE};
            }
        } else if (cc == CharacterClass::SILENT) {
            if (rng() & 1) {
                core = {CardId::FOOTWORK, CardId::LEG_SWEEP, CardId::NOXIOUS_FUMES,
                        CardId::DEADLY_POISON, CardId::BOUNCING_FLASK, CardId::CATALYST, CardId::PIERCING_WAIL};
            } else {
                core = {CardId::ACROBATICS, CardId::CALCULATED_GAMBLE, CardId::BACKFLIP,
                        CardId::FOOTWORK, CardId::AFTER_IMAGE, CardId::BLUR, CardId::REFLEX};
            }
        } else if (cc == CharacterClass::DEFECT) {
            if (rng() & 1) {
                core = {CardId::DEFRAGMENT, CardId::GLACIER, CardId::COOLHEADED,
                        CardId::CAPACITOR, CardId::LOOP, CardId::BIASED_COGNITION, CardId::EQUILIBRIUM};
            } else {
                core = {CardId::DEFRAGMENT, CardId::ELECTRODYNAMICS, CardId::BALL_LIGHTNING,
                        CardId::COLD_SNAP, CardId::SKIM, CardId::HOLOGRAM, CardId::ECHO_FORM};
            }
        } else {
            core = {CardId::MENTAL_FORTRESS, CardId::TALK_TO_THE_HAND, CardId::TANTRUM,
                    CardId::INNER_PEACE, CardId::FEAR_NO_EVIL, CardId::RUSHDOWN,
                    CardId::WALLOP, CardId::HALT, CardId::SCRAWL, CardId::EMPTY_MIND, CardId::PROTECT};
        }
        int added = 0;
        auto alreadyAdded = [&](CardId id) {
            return std::find(guaranteed.begin(), guaranteed.end(), id) != guaranteed.end();
        };
        for (const CardId id : guaranteed) {
            state.deck.obtainRaw(Card(id));
            ++added;
        }
        std::shuffle(core.begin(), core.end(), rng);
        const int coreTarget = support.empty() ? target : std::max(added, target - 1);
        for (const CardId id : core) {
            if (added >= coreTarget) break;
            if (alreadyAdded(id)) continue;
            state.deck.obtainRaw(Card(id));
            ++added;
        }
        if (!support.empty() && added < target) {
            std::shuffle(support.begin(), support.end(), rng);
            for (const CardId id : support) {
                if (added >= target) break;
                if (alreadyAdded(id)) continue;
                state.deck.obtainRaw(Card(id));
                ++added;
            }
        }
        return {added, group};
    }

    static void addSafeBossRelics(GameContext &state, CharacterClass cc, int act, std::mt19937_64 &rng) {
        if (act < 2) return;
        std::vector<RelicId> pool = {
            RelicId::COFFEE_DRIPPER, RelicId::CURSED_KEY, RelicId::ECTOPLASM,
            RelicId::FUSION_HAMMER, RelicId::PHILOSOPHERS_STONE, RelicId::SLAVERS_COLLAR,
            RelicId::SOZU, RelicId::VELVET_CHOKER, RelicId::SNECKO_EYE,
            RelicId::RUNIC_PYRAMID, RelicId::SACRED_BARK, RelicId::BUSTED_CROWN,
        };
        if (cc == CharacterClass::IRONCLAD) {
            pool.push_back(RelicId::BLACK_BLOOD);
            pool.push_back(RelicId::MARK_OF_PAIN);
            pool.push_back(RelicId::RUNIC_CUBE);
        } else if (cc == CharacterClass::SILENT) {
            pool.push_back(RelicId::RING_OF_THE_SERPENT);
        } else if (cc == CharacterClass::DEFECT) {
            pool.push_back(RelicId::FROZEN_CORE);
        } else if (cc == CharacterClass::WATCHER) {
            pool.push_back(RelicId::HOLY_WATER);
        }
        std::shuffle(pool.begin(), pool.end(), rng);
        const int want = act == 2 ? 1 : (1 + static_cast<int>(rng() & 1));
        int added = 0;
        for (RelicId r : pool) {
            if (added >= want) break;
            if (!state.hasRelic(r)) {
                state.obtainRelic(r);
                ++added;
            }
        }
    }

    static MonsterEncounter pickSyntheticEncounter(const GameContext &state, int act, int tier, int asc,
                                                   bool bossChain, std::mt19937_64 &rng) {
        if (tier == 2) {
            if (act == 3 && asc >= 20 && state.secondBoss != MonsterEncounter::INVALID) {
                // When chain practice is enabled, start on boss 1 most of the time (75%) to chain into boss 2.
                const bool startSecond = bossChain ? ((rng() & 3) == 0) : ((rng() & 1) != 0);
                if (startSecond) return state.secondBoss;
            }
            return state.boss;
        }
        if (tier == 1) {
            if (!state.eliteMonsterList.empty()) {
                return state.eliteMonsterList[rng() % state.eliteMonsterList.size()];
            }
            return state.boss;
        }
        if (!state.monsterList.empty()) {
            const std::size_t skip = state.monsterList.size() > 3 ? 2 : 0;
            return state.monsterList[skip + (rng() % (state.monsterList.size() - skip))];
        }
        return state.boss;
    }

    static void applyActRoomFloor(GameContext &state, int act, int tier, std::mt19937_64 &rng) {
        if (act > 1) state.transitionToAct(act);
        if (tier == 2) {
            state.curRoom = Room::BOSS;
            state.floorNum = act == 4 ? 55 : 17 * act - 1;
        } else if (tier == 1) {
            state.curRoom = Room::ELITE;
            state.floorNum = act == 4 ? 54 : (act - 1) * 17 + 7 + static_cast<int>(rng() % 7);
        } else {
            state.curRoom = Room::MONSTER;
            state.floorNum = (act - 1) * 17 + 4 + static_cast<int>(rng() % 10);
        }
    }

    static void removeRandomBasics(GameContext &state, int act, std::mt19937_64 &rng) {
        // Wide removal span to cover thin decks (heavy shop/event removes) and thick decks (few removes).
        const int minRemove = act >= 3 ? 1 : 0;
        const int maxRemove = act == 4 ? 6 : (act == 3 ? 5 : (act == 2 ? 4 : 2));
        const int removals = minRemove + static_cast<int>(rng() % (maxRemove - minRemove + 1));
        for (int r = 0; r < removals; ++r) {
            std::vector<int> basics;
            for (int k = 0; k < static_cast<int>(state.deck.cards.size()); ++k) {
                if (isBasicStrikeOrDefend(state.deck.cards[k].getId())) basics.push_back(k);
            }
            if (basics.size() <= 2) break;
            state.deck.remove(state, basics[rng() % basics.size()]);
        }
    }

    static void obtainCardWithUpgrades(GameContext &state, CardId id, int upgrades) {
        if (static_cast<int>(state.deck.cards.size()) >= Deck::MAX_SIZE) return;
        Card c(id);
        for (int u = 0; u < upgrades && c.canUpgrade(); ++u) c.upgrade();
        state.deck.obtainRaw(c);
    }

    bool startBankCombat(int i, int act, int tier, std::mt19937_64 &rng) {
        if (practiceDeckBank.empty()) return false;
        if (act == 4 && tier == 0) tier = 1;
        const auto &tpl = practiceDeckBank[rng() % practiceDeckBank.size()];

        GameContext state(chars[i], rng(), asc);
        state.setFinalActAvailable(finalAct);
        applyActRoomFloor(state, act, tier, rng);

        std::vector<std::pair<CardId, int>> nonBasics;
        for (const auto &cu : tpl.cards) {
            if (!isBasicStrikeOrDefend(cu.first) && cu.first != CardId::ASCENDERS_BANE) {
                nonBasics.push_back(cu);
            }
        }

        if (act >= 3) {
            state.deck = Deck{};
            std::vector<std::pair<CardId, int>> chosen = tpl.cards;
            // With 50% probability drop 1-2 non-basic cards to simulate incomplete real runs.
            if (nonBasics.size() > 6 && (rng() & 1)) {
                const int drops = 1 + static_cast<int>(rng() & 1);
                for (int d = 0; d < drops; ++d) {
                    std::vector<std::size_t> idxs;
                    for (std::size_t k = 0; k < chosen.size(); ++k) {
                        if (!isBasicStrikeOrDefend(chosen[k].first) && chosen[k].first != CardId::ASCENDERS_BANE) {
                            idxs.push_back(k);
                        }
                    }
                    if (idxs.size() <= 5) break;
                    chosen.erase(chosen.begin() + static_cast<std::ptrdiff_t>(idxs[rng() % idxs.size()]));
                }
            }
            bool hasBane = false;
            for (const auto &cu : chosen) {
                if (cu.first == CardId::ASCENDERS_BANE) hasBane = true;
                obtainCardWithUpgrades(state, cu.first, cu.second);
            }
            if (asc >= 10 && !hasBane) obtainCardWithUpgrades(state, CardId::ASCENDERS_BANE, 0);
        } else {
            // Act 1 / Act 2: realistic mid-run subsample of the winning deck's non-basic cards.
            removeRandomBasics(state, act, rng);
            std::shuffle(nonBasics.begin(), nonBasics.end(), rng);
            const int targetMin = act == 1 ? 4 : 9;
            const int targetMax = act == 1 ? 10 : 17;
            const int want = std::min(static_cast<int>(nonBasics.size()),
                                      targetMin + static_cast<int>(rng() % (targetMax - targetMin + 1)));
            for (int k = 0; k < want; ++k) {
                int upg = nonBasics[k].second;
                if (act == 1 && upg > 0 && (rng() & 1)) upg = 0;
                obtainCardWithUpgrades(state, nonBasics[k].first, upg);
            }
        }

        const int potionCount = static_cast<int>(rng() % (std::min(3, state.potionCapacity) + 1));
        for (int k = 0; k < potionCount; ++k) state.obtainPotion(getRandomPotion(state.potionRng, chars[i]));

        if (!tpl.relics.empty()) {
            std::vector<RelicId> relics = tpl.relics;
            if (act < 3) {
                std::shuffle(relics.begin(), relics.end(), rng);
                const std::size_t maxR = act == 1 ? (1 + (rng() % 3)) : (4 + (rng() % 4));
                if (relics.size() > maxR) relics.resize(maxR);
            } else if (act == 3 && relics.size() > 6) {
                const std::size_t trim = rng() % 3;
                relics.resize(relics.size() - trim);
            }
            for (RelicId r : relics) {
                if (!state.hasRelic(r)) state.obtainRelic(r);
            }
        } else {
            const int relicCount = (tier < 2 && act == 1 ? 0 : 1) + 2 * (act - 1) + static_cast<int>(rng() % 3);
            for (int k = 0; k < relicCount; ++k) {
                const auto rTier = returnRandomRelicTier(state.relicRng, std::min(act, 3));
                state.obtainRelic(state.returnRandomScreenlessRelic(rTier));
            }
            addSafeBossRelics(state, chars[i], act, rng);
        }

        const double hpLow = act == 4 ? 0.60 : 0.55;
        state.curHp = std::max(1, static_cast<int>(state.maxHp * std::uniform_real_distribution<double>(hpLow, 1.0)(rng)));
        state.enterBattle(pickSyntheticEncounter(state, act, tier, asc, practiceBossChain, rng));
        return envs[i].resetPractice(state, rng(), true, 3, practiceBossChain);
    }

    bool startSyntheticCombat(int i, int act, int tier, std::mt19937_64 &rng) {
        if (act == 4 && tier == 0) tier = 1;  // Act 4 has Shield & Spear elite and The Heart boss only.

        const double uSrc = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
        const double bankEff = !practiceDeckBank.empty() ? practiceBankShare : 0.0;
        if (bankEff > 0.0 && uSrc < bankEff) {
            return startBankCombat(i, act, tier, rng);
        }
        const bool useSynergy = practiceSynergyShare > 0.0 && uSrc < bankEff + practiceSynergyShare;

        GameContext state(chars[i], rng(), asc);
        state.setFinalActAvailable(finalAct);
        applyActRoomFloor(state, act, tier, rng);
        removeRandomBasics(state, act, rng);

        // Wide random deck thickness spanning thin (11-18), normal (18-28), and thick (28-38) decks.
        const int minExtra = act == 1 ? 3 : (act == 2 ? 7 : (act == 3 ? 10 : 12));
        const int maxExtra = act == 1 ? 11 : (act == 2 ? 20 : (act == 3 ? 28 : 32));
        const int extraCards = minExtra + static_cast<int>(rng() % (maxExtra - minExtra + 1));
        int seeded = 0;
        std::int8_t synGroup = -1;
        if (useSynergy) {
            const auto res = addSynergyPack(state, chars[i], act, rng);
            seeded = res.first;
            synGroup = static_cast<std::int8_t>(res.second);
        }
        const int remaining = std::max(0, extraCards - seeded);
        const double rareProb = act >= 3 ? 0.15 : 0.10;
        const double uncommonProb = 0.35;
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        for (int k = 0; k < remaining; ++k) {
            const double u = u01(rng);
            const CardRarity rarity = u < rareProb ? CardRarity::RARE
                                                   : (u < rareProb + uncommonProb ? CardRarity::UNCOMMON
                                                                                  : CardRarity::COMMON);
            obtainCardWithUpgrades(state, getRandomClassCardOfRarity(state.cardRng, chars[i], rarity), 0);
        }

        std::bernoulli_distribution upgrade(std::min(0.65, 0.15 + 0.15 * (act - 1)));
        for (int k = 0; k < static_cast<int>(state.deck.cards.size()); ++k) {
            if (state.deck.cards[k].canUpgrade() && upgrade(rng)) state.deck.upgrade(k);
        }

        const int relicCount = (tier < 2 && act == 1 ? 0 : 1) + 2 * (act - 1) + static_cast<int>(rng() % 3);
        for (int k = 0; k < relicCount; ++k) {
            const auto rTier = returnRandomRelicTier(state.relicRng, std::min(act, 3));
            state.obtainRelic(state.returnRandomScreenlessRelic(rTier));
        }
        const int potionCount = static_cast<int>(rng() % (std::min(3, state.potionCapacity) + 1));
        for (int k = 0; k < potionCount; ++k) state.obtainPotion(getRandomPotion(state.potionRng, chars[i]));
        addSafeBossRelics(state, chars[i], act, rng);

        const double hpLow = act == 4 ? 0.60 : 0.55;
        state.curHp = std::max(1, static_cast<int>(state.maxHp * std::uniform_real_distribution<double>(hpLow, 1.0)(rng)));
        state.enterBattle(pickSyntheticEncounter(state, act, tier, asc, practiceBossChain, rng));
        return envs[i].resetPractice(state, rng(), true, useSynergy ? 2 : 1, practiceBossChain,
                                     useSynergy ? synGroup : static_cast<std::int8_t>(-1));
    }

    bool startStratifiedPractice(int i, std::mt19937_64 &rng) {
        std::array<double, 12> nonBossWeights{};
        std::array<double, 4> actWeights = practiceActWeights;
        if (!finalAct && combatPool[11].empty()) actWeights[3] = 0.0;
        const bool anyAct = std::any_of(actWeights.begin(), actWeights.end(), [](double w) { return w > 0; });

        if (practiceMixFraction > 0.0 && anyAct && std::bernoulli_distribution(practiceMixFraction)(rng)) {
            const int act = static_cast<int>(std::discrete_distribution<std::size_t>(actWeights.begin(), actWeights.end())(rng)) + 1;
            const bool isBoss = std::bernoulli_distribution(practiceBossFraction)(rng);
            const int tier = isBoss ? 2 : (act == 4 ? 1 : ((rng() & 1) ? 1 : 0));
            return startSyntheticCombat(i, act, tier, rng);
        }

        double nonBossTotal = 0.0;
        for (std::size_t j = 0; j < combatPool.size(); ++j) {
            const auto tier = j % 3;
            if (tier == 2 || combatPool[j].empty()) continue;
            nonBossWeights[j] = actWeights[j / 3] * (tier == 1 ? 2 : 1);
            nonBossTotal += nonBossWeights[j];
        }
        const bool boss = anyAct && (nonBossTotal == 0.0 ? practiceBossFraction > 0.0
                                                         : std::bernoulli_distribution(practiceBossFraction)(rng));
        std::size_t index;
        if (boss) {
            const auto act = std::discrete_distribution<std::size_t>(actWeights.begin(), actWeights.end())(rng);
            index = act * 3 + 2;
            if (combatPool[index].empty()) return startSyntheticCombat(i, static_cast<int>(act) + 1, 2, rng);
        } else {
            if (nonBossTotal == 0.0) {
                if (practiceMixFraction > 0.0 && anyAct) {
                    const int act = static_cast<int>(std::discrete_distribution<std::size_t>(actWeights.begin(), actWeights.end())(rng)) + 1;
                    const int tier = act == 4 ? 1 : ((rng() & 1) ? 1 : 0);
                    return startSyntheticCombat(i, act, tier, rng);
                }
                return false;
            }
            index = std::discrete_distribution<std::size_t>(nonBossWeights.begin(), nonBossWeights.end())(rng);
        }
        const auto &bucket = combatPool[index];
        auto snapshot = bucket[rng() % bucket.size()];
        if (boss && !std::bernoulli_distribution(0.1)(rng)) {
            // Estimate learnability from repeated attempts, with a symmetric prior for new snapshots.
            std::vector<double> weights;
            weights.reserve(bucket.size());
            for (const auto &entry : bucket) {
                const double p = (entry->wins + 2.0) / (entry->attempts + 4.0);
                const double uncertainty = p * (1.0 - p);
                weights.push_back(uncertainty * uncertainty * uncertainty);
            }
            snapshot = bucket[std::discrete_distribution<std::size_t>(weights.begin(), weights.end())(rng)];
        }
        if (!envs[i].resetPractice(*snapshot->state, rng(), false, 0, practiceBossChain)) return false;
        if (boss) activePractice[i] = std::move(snapshot);
        return true;
    }

    bool startPractice(int i, std::uint64_t resetSeed) {
        std::mt19937_64 rng(resetSeed ^ 0x0d202e62883b7ff1ULL);
        if (practiceBossFraction >= 0.0) return startStratifiedPractice(i, rng);

        std::array<int, 12> weights{};
        int total = 0;
        for (std::size_t j = 0; j < combatPool.size(); ++j) {
            if (!combatPool[j].empty()) {
                weights[j] = (1 << (j % 3)) * (1 + static_cast<int>(j / 3));
                total += weights[j];
            }
        }
        if (!total) return false;
        int ticket = static_cast<int>(rng() % total);
        for (std::size_t j = 0; j < weights.size(); ++j) {
            if (ticket < weights[j]) {
                const auto &bucket = combatPool[j];
                const auto &snapshot = bucket[rng() % bucket.size()];
                return envs[i].resetPractice(*snapshot->state, rng());
            }
            ticket -= weights[j];
        }
        return false;
    }

    py::array_t<float> actionPreviews() const {
        py::array_t<float> out({n, N_ACTIONS, ACTION_PREVIEW_W});
        auto *data = out.mutable_data();
        const auto *valid = mask.data();
        {
            py::gil_scoped_release nogil;
#pragma omp parallel for num_threads(threads) schedule(static)
            for (int i = 0; i < n; ++i)
                envs[i].actionPreviews(data + i * N_ACTIONS * ACTION_PREVIEW_W, valid + i * N_ACTIONS);
        }
        return out;
    }

    static std::uint64_t criticMoveKey(const Env &e) {
        auto mix = [](std::uint64_t h, std::uint64_t v) { return (h ^ v) * 1099511628211ULL; };
        std::uint64_t h = 14695981039346656037ULL;
        h = mix(h, e.episode.seed);
        h = mix(h, static_cast<std::uint64_t>(e.gc.floorNum));
        h = mix(h, static_cast<std::uint64_t>(e.bc.turn));
        h = mix(h, static_cast<std::uint64_t>(e.bc.aiRng.counter));
        h = mix(h, e.bc.aiRng.seed0);
        h = mix(h, static_cast<std::uint64_t>(e.bc.player.curHp));
        h = mix(h, static_cast<std::uint64_t>(e.bc.player.block));
        h = mix(h, static_cast<std::uint64_t>(e.bc.monsters.monsterCount));
        for (int i = 0; i < e.bc.monsters.monsterCount && i < 5; ++i) {
            const auto &m = e.bc.monsters.arr[i];
            h = mix(h, static_cast<std::uint64_t>(m.id));
            h = mix(h, static_cast<std::uint64_t>(m.curHp));
            h = mix(h, static_cast<std::uint64_t>(m.block));
            h = mix(h, static_cast<std::uint64_t>(m.miscInfo));
            h = mix(h, static_cast<std::uint64_t>(m.moveHistory[0]));
            h = mix(h, m.statusBits);
        }
        return h;
    }

    // Separate from all public observations and previews. Only the learner requests it.
    static void writeCritic(const Env &e, std::int16_t *out, CriticMoveCache *cache = nullptr) {
        std::fill_n(out, CRITIC_W, 0);
        if (e.inBattle) {
            const auto &draw = e.bc.cards.drawPile;
            for (int i = 0; i < MAX_PILE && i < draw.size(); ++i) {
                const auto &card = draw[draw.size() - 1 - i];
                out[2 * i] = static_cast<int>(card.id) + 1;
                out[2 * i + 1] = card.upgraded;
            }
            if (e.isValid(ACT_END_TURN)) {
                const std::uint64_t key = cache ? criticMoveKey(e) : 0;
                if (cache && cache->valid && cache->key == key) {
                    std::copy_n(cache->moves.data(), CRITIC_MOVES, out + CRITIC_DRAW);
                } else {
                    // STS1 rolls during enemy turns, with scripted moves and extra RNG draws.
                    // Advance a disposable combat copy through the real turn scheduler.
                    std::array<std::int16_t, CRITIC_MOVES> moves{};
                    auto trial = e.bc;
                    search::Action(search::ActionType::END_TURN).execute(trial);
                    if (!trial.isBattleOver && trial.turn > e.bc.turn) {
                        for (int i = 0; i < CRITIC_MOVES && i < e.bc.monsters.monsterCount
                                        && i < trial.monsters.monsterCount; ++i) {
                            const auto &before = e.bc.monsters.arr[i];
                            const auto &after = trial.monsters.arr[i];
                            if (before.id == after.id && !after.isDeadOrEscaped())
                                moves[i] = static_cast<std::int16_t>(after.moveHistory[0]);
                        }
                    }
                    std::copy_n(moves.data(), CRITIC_MOVES, out + CRITIC_DRAW);
                    if (cache) {
                        cache->key = key;
                        cache->moves = moves;
                        cache->valid = true;
                    }
                }
            }
        }
        const auto &g = e.gc;
        auto *future = out + CRITIC_DRAW + CRITIC_MOVES;
        for (int i = g.monsterListOffset; i < g.monsterList.size(); ++i)
            future[i - g.monsterListOffset] = static_cast<int>(g.monsterList[i]) + 1;
        for (int i = g.eliteMonsterListOffset; i < g.eliteMonsterList.size(); ++i)
            future[16 + i - g.eliteMonsterListOffset] = static_cast<int>(g.eliteMonsterList[i]) + 1;
        if (g.boss != MonsterEncounter::INVALID)
            future[26] = static_cast<int>(g.boss) + 1;
        if (g.act == 3 && g.secondBoss != MonsterEncounter::INVALID)
            future[27] = static_cast<int>(g.secondBoss) + 1;
        // STS1 rolls events at room entry. Pool membership carries no promised order.
        auto *events = future + CRITIC_ENCOUNTERS;
        const std::vector<Event> *eventPools[] = {&g.eventList, &g.shrineList, &g.specialOneTimeEventList};
        for (int i = 0; i < 3; ++i) {
            for (auto id : *eventPools[i]) {
                const int raw = static_cast<int>(id);
                events[i * CRITIC_EVENT_POOL + raw] = raw + 1;
            }
        }
        auto *relics = events + 3 * CRITIC_EVENT_POOL;
        const std::vector<RelicId> *pools[] = {&g.commonRelicPool, &g.uncommonRelicPool, &g.rareRelicPool,
                                              &g.shopRelicPool, &g.bossRelicPool};
        for (int i = 0; i < 5; ++i) {
            // Preserve the stored order: combat rewards and boss chests draw from
            // the front, while shops draw from the back of their requested pool.
            const auto &pool = *pools[i];
            for (int k = 0; k < static_cast<int>(pool.size()) && k < CRITIC_RELIC_POOL; ++k)
                relics[i * CRITIC_RELIC_POOL + k] = static_cast<int>(pool[k]) + 1;
        }
    }

    void enableCriticTraining() {
        finalCritic.assign(n * CRITIC_W, 0);
        finalCriticMask = py::array_t<std::uint8_t>({n, N_ACTIONS});
        finalCriticPreviews = py::array_t<float>({n, N_ACTIONS, ACTION_PREVIEW_W});
    }

    py::array_t<std::int16_t> criticInputs(bool final) const {
        if (finalCritic.empty()) throw std::logic_error("Enable critic training before requesting critic inputs");
        py::array_t<std::int16_t> out({n, CRITIC_W});
        auto *data = out.mutable_data();
        if (final) {
            for (int i = 0; i < n; ++i) {
                auto *row = data + i * CRITIC_W;
                if (truncated.data()[i]) std::copy_n(finalCritic.data() + i * CRITIC_W, CRITIC_W, row);
                else std::fill_n(row, CRITIC_W, 0);
            }
        } else {
            py::gil_scoped_release nogil;
#pragma omp parallel for num_threads(threads) schedule(static)
            for (int i = 0; i < n; ++i) writeCritic(envs[i], data + i * CRITIC_W, &criticMoveCache[i]);
        }
        return out;
    }

    void reset(const std::vector<std::uint64_t> &seeds) {
        if (static_cast<int>(seeds.size()) != n) throw std::invalid_argument("need one seed per env");
        for (auto &bucket : combatPool) bucket.clear();
        for (auto &c : criticMoveCache) c.valid = false;
        std::fill(activePractice.begin(), activePractice.end(), nullptr);
        std::fill(finishedPractice.begin(), finishedPractice.end(), nullptr);
        for (int i = 0; i < n; ++i) {
            const auto sc = Env::sampleStartCurriculum(seeds[i], chars[i], startShare, startMax, thinShare, synergyStartShare);
            envs[i].reset(seeds[i], asc, finalAct, chars[i], sc.cards, sc.thin, sc.kind);
            envs[i].episode.seed = seeds[i];
            nextSeed[i] = seeds[i] + n;
            finished[i].clear();
            terminated.mutable_data()[i] = truncated.mutable_data()[i] = won.mutable_data()[i] = 0;
            refresh(i);
        }
    }

    // Returns the number of actions that were not valid (those slots are left unchanged).
    int step(py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> actions) {
        if (actions.size() != n) throw std::invalid_argument("need one action per env");
        const auto *a = actions.data();
        auto *term = terminated.mutable_data(), *trunc = truncated.mutable_data(), *w = won.mutable_data();
        int invalid = 0;
        {
            py::gil_scoped_release nogil;
#pragma omp parallel for num_threads(threads) schedule(static) reduction(+:invalid)
            for (int i = 0; i < n; ++i) {
                auto &e = envs[i];
                term[i] = trunc[i] = w[i] = 0;
                if (!e.step(a[i])) { ++invalid; continue; }
                const bool over = e.done();
                const bool cut = !over && maxSteps > 0 && e.steps >= maxSteps;
                if (over || cut) {
                    term[i] = over; trunc[i] = cut; w[i] = e.won();
                    e.observe(finalObs.mutable_data(i, 0));
                    if (cut && !finalCritic.empty()) {
                        writeCritic(e, finalCritic.data() + i * CRITIC_W);
                        auto *legal = finalCriticMask.mutable_data(i, 0);
                        e.mask(legal);
                        e.actionPreviews(finalCriticPreviews.mutable_data(i, 0, 0), legal);
                    }
                    e.episode.truncated = cut;
                    if (record) finished[i].push_back(e);   // nothing to report without the log
                    if (practiceBossFraction >= 0.0) finishedPractice[i] = std::move(activePractice[i]);
                    if (i < runSlots || !startPractice(i, nextSeed[i])) {
                        auto snapshot = std::move(e.combatStart);
                        const auto sc = Env::sampleStartCurriculum(nextSeed[i], chars[i], startShare, startMax,
                                                                   thinShare, synergyStartShare);
                        e.reset(nextSeed[i], asc, finalAct, chars[i], sc.cards, sc.thin, sc.kind);
                        if (snapshot) e.combatStart = std::move(snapshot);
                    }
                    nextSeed[i] += n;
                }
                refresh(i);
            }
        }
        for (std::size_t i = 0; i < finishedPractice.size(); ++i) {
            auto snapshot = std::move(finishedPractice[i]);
            if (snapshot && term[i]) {
                ++snapshot->attempts;
                snapshot->wins += w[i];
            }
        }
        if (poolCapacity) collectCombatStarts();
        return invalid;
    }

    // Finished runs since the last call, as dicts, each with "slot" (none when record is off).
    py::list popEpisodes() {
        py::list out;
        for (int i = 0; i < n; ++i) {
            for (const auto &e : finished[i]) {
                py::dict d;
                if (e.practice) {
                    static constexpr const char *const srcNames[] = {"real", "random", "synergy", "bank"};
                    static constexpr const char *const synNames[] = {"exhaust", "evolve", "barricade", "strength"};
                    d["practice"] = true;
                    d["synthetic"] = e.practiceSynthetic;
                    d["practice_source"] = srcNames[e.practiceSource < 4 ? e.practiceSource : 0];
                    if (e.practiceSynergyGroup >= 0 && e.practiceSynergyGroup < 4) {
                        d["synergy_group"] = synNames[e.practiceSynergyGroup];
                    } else {
                        d["synergy_group"] = py::none();
                    }
                    d["seed"] = e.episode.seed;
                    d["source_seed"] = e.gc.seed;
                    d["won"] = e.won();
                    d["truncated"] = e.episode.truncated;
                    d["stalled"] = e.stalled;
                    d["escaped"] = e.bc.smoked;
                    d["act"] = e.gc.act;
                    d["floor"] = e.gc.floorNum;
                    d["room"] = roomStrings[static_cast<int>(e.gc.curRoom)];
                    d["hp_lost"] = e.practiceStartHp - std::max<int>(0, e.bc.player.curHp);
                    d["act4_chain"] = e.practiceAct4Chain;
                    d["act4_reached_heart"] = e.practiceAct4ReachedHeart;
                    d["shield_hp_loss"] = e.practiceShieldHpLoss;
                    d["heart_entry_hp"] = e.practiceHeartEntryHp;
                    d["heart_entry_potions"] = e.practiceHeartEntryPotions;
                } else {
                    d = episodeDict(e);
                }
                d["slot"] = i;
                out.append(d);
            }
            finished[i].clear();
        }
        return out;
    }
};

template <typename T, std::size_t N>
py::list names(const T (&arr)[N]) {
    py::list l;
    for (const auto &s : arr) l.append(std::string(s));
    return l;
}

}  // namespace

PYBIND11_MODULE(sts_env, m) {
    m.doc() = "sts-sim RL environment (Ironclad, Silent, Defect, Watcher; A0 to A20); see docs/env.md";
    m.attr("OBS_SIZE") = OBS_SIZE;
    m.attr("OBS_VERSION") = OBS_VERSION;
    m.attr("N_ACTIONS") = N_ACTIONS;
    m.attr("CRITIC_INPUT_W") = VecEnv::CRITIC_W;
    m.attr("CRITIC_INPUT_VERSION") = VecEnv::CRITIC_VERSION;
    m.attr("CRITIC_INPUT_LAYOUT") = py::make_tuple(VecEnv::CRITIC_DRAW, VecEnv::CRITIC_MOVES,
                                                 VecEnv::CRITIC_ENCOUNTERS, 3 * VecEnv::CRITIC_EVENT_POOL,
                                                 5 * VecEnv::CRITIC_RELIC_POOL);
    m.attr("CRITIC_MOVE_NAMES") = names(monsterMoveStrings);
    m.attr("N_CHOICES") = N_CHOICES;
    m.attr("ACT_PLAY") = ACT_PLAY;
    m.attr("ACT_POTION") = ACT_POTION;
    m.attr("ACT_DISCARD") = ACT_DISCARD;
    m.attr("ACT_END_TURN") = ACT_END_TURN;
    m.attr("ACTION_PREVIEW_VERSION") = ACTION_PREVIEW_VERSION;
    m.attr("ACTION_PREVIEW_W") = ACTION_PREVIEW_W;
    m.attr("ACT_CHOOSE") = ACT_CHOOSE;
    m.attr("ACT_CONFIRM") = ACT_CONFIRM;

    py::dict layout;   // observation blocks: name -> (offset, rows, row width)
    layout["global"] = py::make_tuple(OBS_GLOBAL, 1, N_GLOBAL);
    layout["relics"] = py::make_tuple(OBS_RELICS, MAX_RELICS, RELIC_W);
    layout["map"] = py::make_tuple(OBS_MAP, 15 * 7, MAP_W);
    layout["choices"] = py::make_tuple(OBS_CHOICES, N_CHOICES, CHOICE_W);
    layout["deck"] = py::make_tuple(OBS_DECK, MAX_DECK, CARD_W);
    layout["player"] = py::make_tuple(OBS_PLAYER, 1, N_PLAYER_BASE + N_PLAYER_STATUS);
    layout["monsters"] = py::make_tuple(OBS_MONSTERS, 5, MONSTER_W);
    layout["hand"] = py::make_tuple(OBS_HAND, 10, HAND_W);
    layout["draw"] = py::make_tuple(OBS_DRAW, MAX_PILE, CARD_W);
    layout["discard"] = py::make_tuple(OBS_DISCARD, MAX_PILE, CARD_W);
    layout["exhaust"] = py::make_tuple(OBS_EXHAUST, MAX_PILE, CARD_W);
    layout["class"] = py::make_tuple(OBS_CLASS, 1, N_CLASS);   // v2: character, stance, orbs, retains
    m.attr("OBS_LAYOUT") = layout;
    m.attr("MONSTER_BASE") = MONSTER_BASE;
    m.attr("N_PLAYER_BASE") = N_PLAYER_BASE;
    m.attr("CHOICE_EVENT") = CHOICE_EVENT;
    m.attr("CLASS_ORBS") = CLASS_ORBS;
    m.attr("CLASS_RETAIN") = CLASS_RETAIN;
    m.attr("CLASS_DEFECT") = CLASS_DEFECT;
    m.attr("MAX_ORBS") = MAX_ORBS;
    m.attr("ORB_W") = ORB_W;
    m.attr("CHARACTERS") = py::make_tuple("IRONCLAD", "SILENT", "DEFECT", "WATCHER");   // CharacterClass order
    m.attr("STANCE_NAMES") = py::make_tuple("NEUTRAL", "CALM", "WRATH", "DIVINITY");    // Stance enum order
    m.attr("ORB_NAMES") = py::make_tuple("EMPTY", "DARK", "FROST", "PLASMA", "LIGHTNING");  // Orb enum (FUSION = Plasma)

    // Name tables, indexed by the raw enum value (the observation stores value + 1).
    m.attr("CARD_NAMES") = names(cardNames);
    m.attr("CARD_GAME_IDS") = names(cardStringIds);
    m.attr("CARD_IDS") = names(cardStringIds);   // the game's card ids
    {
        // What a card's text says, for an agent to read instead of learning it by playing the card: [upgraded][raw id]
        static constexpr const char* own[] = {"damage", "cost", "x_cost", "attack", "skill", "power", "curse", "status",
                                              "common", "uncommon", "rare", "basic", "targets_enemy", "exhaust",
                                              "ethereal", "innate", "retain"};
        const py::ssize_t nOwn = std::size(own), nCards = std::size(cardNames), w = nOwn + CARD_FACT_COUNT;
        py::array_t<float> facts({py::ssize_t{2}, nCards, w});
        auto f = facts.mutable_unchecked<3>();
        py::list factNames;
        for (auto n : own) factNames.append(n);
        for (auto n : cardFactNames) factNames.append(n);
        for (int u = 0; u < 2; ++u) {
            for (py::ssize_t k = 0; k < nCards; ++k) {
                const auto id = static_cast<CardId>(k);
                const auto type = getCardType(id);
                const auto rarity = getCardRarity(id);
                const int damage = std::max(getBaseDamage(id, u), 0);
                const float row[] = {
                    static_cast<float>(damage), static_cast<float>(std::max(getEnergyCost(id, u), 0)), float(isXCost(id)),
                    float(type == CardType::ATTACK), float(type == CardType::SKILL), float(type == CardType::POWER),
                    float(type == CardType::CURSE), float(type == CardType::STATUS),
                    float(rarity == CardRarity::COMMON), float(rarity == CardRarity::UNCOMMON),
                    float(rarity == CardRarity::RARE), float(rarity == CardRarity::BASIC),
                    float(cardTargetsEnemy(id, u)), float(doesCardExhaust(id, u)), float(isCardEthereal(id, u)),
                    float(isCardInnate(id, u)), float(doesCardSelfRetain(id, u))};
                for (py::ssize_t i = 0; i < nOwn; ++i) f(u, k, i) = row[i];
                for (int i = 0; i < CARD_FACT_COUNT; ++i) f(u, k, nOwn + i) = cardFacts[u][k][i];
                if (damage > 0 && f(u, k, nOwn) == 0) f(u, k, nOwn) = 1;   // hits: Shiv's damage is not in its class
            }
        }
        m.attr("CARD_FACTS") = facts;
        m.attr("CARD_FACT_NAMES") = py::tuple(factNames);
    }
    {
        // The same for relics and potions: [raw id, fact]. Tier and rarity come first, from the core's tables
        static constexpr const char* tiers[] = {"common", "uncommon", "rare", "boss", "shop", "starter", "special_tier"};
        static constexpr const char* rarities[] = {"common", "uncommon", "rare"};
        const py::ssize_t nTiers = std::size(tiers), nRarities = std::size(rarities);
        const py::ssize_t nRelics = std::size(relicFacts), nPotions = std::size(potionFacts);
        py::array_t<float> rf({nRelics, nTiers + RELIC_FACT_COUNT}), pf({nPotions, nRarities + POTION_FACT_COUNT});
        auto r = rf.mutable_unchecked<2>();
        auto q = pf.mutable_unchecked<2>();
        py::list relicNames_, potionNames_;
        for (auto n : tiers) relicNames_.append(n);
        for (auto n : relicFactNames) relicNames_.append(n);
        for (auto n : rarities) potionNames_.append(n);
        for (auto n : potionFactNames) potionNames_.append(n);
        for (py::ssize_t k = 0; k < nRelics; ++k) {
            const int tier = static_cast<int>(getRelicTier(static_cast<RelicId>(k)));
            for (py::ssize_t i = 0; i < nTiers; ++i) r(k, i) = float(i == tier);
            for (int i = 0; i < RELIC_FACT_COUNT; ++i) r(k, nTiers + i) = relicFacts[k][i];
        }
        for (py::ssize_t k = 0; k < nPotions; ++k) {
            const int rarity = static_cast<int>(getPotionRarity(static_cast<Potion>(k)));
            for (py::ssize_t i = 0; i < nRarities; ++i) q(k, i) = float(i == rarity);
            for (int i = 0; i < POTION_FACT_COUNT; ++i) q(k, nRarities + i) = potionFacts[k][i];
        }
        m.attr("RELIC_FACTS") = rf;
        m.attr("RELIC_FACT_NAMES") = py::tuple(relicNames_);
        m.attr("POTION_FACTS") = pf;
        m.attr("POTION_FACT_NAMES") = py::tuple(potionNames_);
    }
    m.attr("RELIC_NAMES") = names(relicNames);
    m.attr("RELIC_GAME_IDS") = names(relicIds);
    m.attr("POTION_NAMES") = names(potionNames);
    m.attr("MONSTER_NAMES") = names(monsterIdStrings);
    m.attr("ENCOUNTER_NAMES") = names(monsterEncounterStrings);
    m.attr("EVENT_NAMES") = names(eventGameNames);
    m.attr("ROOM_NAMES") = names(roomStrings);
    m.attr("INTENT_NAMES") = names(intentStrings);
    m.attr("PLAYER_STATUS_NAMES") = names(playerStatusEnumStrings);
    m.attr("MONSTER_STATUS_NAMES") = names(monsterStatusEnumStrings);
    m.attr("SCREEN_NAMES") = py::make_tuple("INVALID", "EVENT", "REWARDS", "BOSS_RELIC", "CARD_SELECT", "MAP",
                                            "TREASURE", "REST", "SHOP", "BATTLE");
    m.attr("CHOICE_KINDS") = py::make_tuple("NONE", "CARD", "RELIC", "POTION", "GOLD", "KEY", "SKIP", "MAP_NODE",
                                            "EVENT_OPTION", "NEOW_OPTION", "REST_OPTION", "CARD_REMOVE", "OPEN_CHEST",
                                            "MATCH_CARD", "SINGING_BOWL");

    py::class_<Env>(m, "Env")
        .def(py::init<>())
        .def("reset", [](Env &e, std::uint64_t seed, int asc, bool finalAct, const py::object &character,
                         const std::vector<int> &startCards, bool startThin) {
                 std::vector<CardId> start;
                 for (const int id : startCards) start.push_back(static_cast<CardId>(id));
                 e.reset(seed, asc, finalAct, toCharacter(character), start, startThin);
             }, py::arg("seed"), py::arg("ascension"), py::arg("final_act") = true, py::arg("character") = 0,
             py::arg("start_cards") = std::vector<int>{}, py::arg("start_thin") = false)
        .def("step", &Env::step)
        .def("is_valid", &Env::isValid)
        .def("observe", [](const Env &e) { py::array_t<float> o(std::vector<py::ssize_t>{OBS_SIZE}); e.observe(o.mutable_data()); return o; })
        .def("mask", [](const Env &e) { py::array_t<std::uint8_t> o(std::vector<py::ssize_t>{N_ACTIONS}); e.mask(o.mutable_data()); return o; })
        .def("action_previews", [](const Env &e) {
            std::array<std::uint8_t, N_ACTIONS> valid;
            e.mask(valid.data());
            py::array_t<float> out({N_ACTIONS, ACTION_PREVIEW_W});
            e.actionPreviews(out.mutable_data(), valid.data());
            return out;
        })
        .def("clone", [](const Env &e) { return Env(e); })
        .def("reseed", &Env::reseed, py::arg("seed"),
             "Determinize all hidden future RNG streams, encounter queues, relic pools, and draw pile from seed")
        .def("episode", &episodeDict, "the run so far: episode log + current state")
        .def_readwrite("record", &Env::record)
        .def_readwrite("loop_cut", &Env::loopCut)
        .def_readwrite("stall_turns", &Env::stallTurns)
        .def_property_readonly("stalled", [](const Env &e) { return e.stalled; })
        .def_property_readonly("done", &Env::done)
        .def_property_readonly("won", &Env::won)
        .def_property_readonly("lost", [](const Env &e) { return e.gc.outcome == GameOutcome::PLAYER_LOSS; })
        .def_property_readonly("floor", [](const Env &e) { return e.gc.floorNum; })
        .def_property_readonly("seed", [](const Env &e) { return e.episode.seed; })
        .def_property_readonly("character", [](const Env &e) { return characterClassEnumNames[static_cast<int>(e.gc.cc)]; })
        .def_property_readonly("steps", [](const Env &e) { return e.steps; });

    py::class_<VecEnv>(m, "VecEnv")
        .def(py::init<int, int, int, std::int64_t, bool, bool, const py::object &, double, int, double, bool, int, double>(),
             py::arg("n"), py::arg("ascension"),
             py::arg("threads") = 1, py::arg("max_steps") = 0, py::arg("final_act") = true, py::arg("record") = true,
             py::arg("characters") = py::none(), py::arg("start_share") = 0.0, py::arg("start_max") = 0, py::arg("thin_share") = 0.0,
             py::arg("loop_cut") = false, py::arg("stall_turns") = 0, py::arg("synergy_start_share") = 0.0)
        .def("reset", &VecEnv::reset)
        .def("step", &VecEnv::step)
        .def("action_previews", &VecEnv::actionPreviews)
        .def("enable_critic_training", &VecEnv::enableCriticTraining)
        .def("critic_inputs", &VecEnv::criticInputs, py::arg("final") = false)
        .def_readonly("final_critic_mask", &VecEnv::finalCriticMask)
        .def_readonly("final_critic_previews", &VecEnv::finalCriticPreviews)
        .def("pop_episodes", &VecEnv::popEpisodes)
        .def("configure_practice", &VecEnv::configurePractice)
        .def("configure_practice_sampling", &VecEnv::configurePracticeSampling)
        .def("configure_practice_mix", &VecEnv::configurePracticeMix,
             py::arg("mix_fraction"), py::arg("synergy_share"), py::arg("bank_share") = 0.0)
        .def("configure_practice_chain", &VecEnv::configurePracticeChain)
        .def("set_practice_deck_bank", &VecEnv::setPracticeDeckBank)
        .def_property_readonly("practice_deck_bank_size", &VecEnv::practiceDeckBankSize)
        .def_property_readonly("practice_pool_size", &VecEnv::practicePoolSize)
        .def_readonly("practice", &VecEnv::practice)
        .def_readonly("obs", &VecEnv::obs)
        .def_readonly("final_obs", &VecEnv::finalObs)
        .def_readonly("mask", &VecEnv::mask)
        .def_readonly("terminated", &VecEnv::terminated)
        .def_readonly("truncated", &VecEnv::truncated)
        .def_readonly("won", &VecEnv::won)
        .def_readonly("floor", &VecEnv::floor)
        .def_readonly("seed", &VecEnv::seed)
        .def_readonly("character", &VecEnv::character)
        .def_readonly("n", &VecEnv::n)
        .def("env", [](const VecEnv &v, int i) { return Env(v.envs.at(i)); }, "a copy of slot i")
        .def("episode", [](const VecEnv &v, int i) { return episodeDict(v.envs.at(i)); }, "slot i's run so far");

    m.def("batch_observe", [](const py::list &envList, int threads) {
        const int n = static_cast<int>(envList.size());
        std::vector<const Env *> ptrs(n);
        for (int i = 0; i < n; ++i) ptrs[i] = envList[i].cast<const Env *>();
        py::array_t<float> obs({n, OBS_SIZE});
        py::array_t<std::uint8_t> mask({n, N_ACTIONS});
        py::array_t<float> previews({n, N_ACTIONS, ACTION_PREVIEW_W});
        auto *obs_p = obs.mutable_data();
        auto *mask_p = mask.mutable_data();
        auto *prev_p = previews.mutable_data();
        const int t = std::max(1, std::min(threads, n));
        {
            py::gil_scoped_release nogil;
#pragma omp parallel for num_threads(t) schedule(dynamic, 16)
            for (int i = 0; i < n; ++i) {
                auto *m_row = mask_p + static_cast<std::size_t>(i) * N_ACTIONS;
                auto *o_row = obs_p + static_cast<std::size_t>(i) * OBS_SIZE;
                auto *p_row = prev_p + static_cast<std::size_t>(i) * N_ACTIONS * ACTION_PREVIEW_W;
                ptrs[i]->mask(m_row);
                ptrs[i]->observe(o_row, m_row);
                if (ptrs[i]->inBattle) {
                    ptrs[i]->actionPreviews(p_row, m_row);
                } else {
                    std::fill_n(p_row, N_ACTIONS * ACTION_PREVIEW_W, 0.0f);
                }
            }
        }
        return py::make_tuple(obs, mask, previews);
    }, py::arg("envs"), py::arg("threads") = 16,
       "OpenMP-parallel observe + mask + action_previews for a list of Env objects");

    m.def("batch_step", [](const py::list &envList,
                           const py::array_t<std::int64_t, py::array::c_style | py::array::forcecast> &actions,
                           int threads) {
        const int n = static_cast<int>(envList.size());
        if (actions.ndim() != 1 || actions.shape(0) != n)
            throw std::invalid_argument("actions length must match envs length");
        std::vector<Env *> ptrs(n);
        for (int i = 0; i < n; ++i) ptrs[i] = envList[i].cast<Env *>();
        const auto *acts_p = actions.data();
        py::array_t<std::uint8_t> done(shape1(n));
        py::array_t<std::int32_t> floor(shape1(n));
        auto *done_p = done.mutable_data();
        auto *floor_p = floor.mutable_data();
        const int t = std::max(1, std::min(threads, n));
        {
            py::gil_scoped_release nogil;
#pragma omp parallel for num_threads(t) schedule(dynamic, 16)
            for (int i = 0; i < n; ++i) {
                ptrs[i]->step(static_cast<int>(acts_p[i]));
                done_p[i] = ptrs[i]->done() ? 1 : 0;
                floor_p[i] = ptrs[i]->gc.floorNum;
            }
        }
        return py::make_tuple(done, floor);
    }, py::arg("envs"), py::arg("actions"), py::arg("threads") = 16,
       "OpenMP-parallel step for a list of Env objects, returning (done, floor)");
}

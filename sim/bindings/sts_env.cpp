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
    std::array<double, 4> practiceActWeights{};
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
           double startShare, int startMax, double thinShare, bool loopCut = false, int stallTurns = 0)
        : n(n), asc(asc), threads(threads), maxSteps(maxSteps), finalAct(finalAct), record(record),
          startShare(startShare), startMax(startMax), thinShare(thinShare),
          chars(n, CharacterClass::IRONCLAD), envs(n), nextSeed(n), finished(n), obs({n, OBS_SIZE}),
          finalObs({n, OBS_SIZE}), mask({n, N_ACTIONS}), terminated(shape1(n)), truncated(shape1(n)), won(shape1(n)),
          floor(shape1(n)), seed(shape1(n)), character(shape1(n)), practice(shape1(n)), runSlots(n),
          criticMoveCache(n) {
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

    bool startSyntheticBoss(int i, int act, std::mt19937_64 &rng) {
        GameContext state(chars[i], rng(), asc);
        state.setFinalActAvailable(finalAct);
        if (act > 1) state.transitionToAct(act);
        state.floorNum = act == 4 ? 55 : 17 * act - 1;
        state.curRoom = Room::BOSS;

        const int extraCards = 5 + 6 * (act - 1) + static_cast<int>(rng() % 5);
        for (int k = 0; k < extraCards; ++k) {
            state.deck.obtainRaw(Card(getTrulyRandomCard(state.cardRng, chars[i])));
        }
        std::bernoulli_distribution upgrade(0.15 + 0.15 * (act - 1));
        for (int k = 0; k < static_cast<int>(state.deck.cards.size()); ++k) {
            if (state.deck.cards[k].canUpgrade() && upgrade(rng)) state.deck.upgrade(k);
        }
        const int relicCount = 1 + 2 * (act - 1) + static_cast<int>(rng() % 3);
        for (int k = 0; k < relicCount; ++k) {
            const auto tier = returnRandomRelicTier(state.relicRng, act);
            state.obtainRelic(state.returnRandomScreenlessRelic(tier));
        }
        const int potionCount = static_cast<int>(rng() % (std::min(3, state.potionCapacity) + 1));
        for (int k = 0; k < potionCount; ++k) state.obtainPotion(getRandomPotion(state.potionRng, chars[i]));
        state.curHp = std::max(1, static_cast<int>(state.maxHp * std::uniform_real_distribution<double>(0.5, 1.0)(rng)));
        state.enterBattle(state.boss);
        return envs[i].resetPractice(state, rng());
    }

    bool startStratifiedPractice(int i, std::mt19937_64 &rng) {
        std::array<double, 12> nonBossWeights{};
        std::array<double, 4> bossWeights = practiceActWeights;
        if (!finalAct && combatPool[11].empty()) bossWeights[3] = 0.0;
        double nonBossTotal = 0.0;
        for (std::size_t j = 0; j < combatPool.size(); ++j) {
            const auto tier = j % 3;
            if (tier == 2 || combatPool[j].empty()) continue;
            nonBossWeights[j] = practiceActWeights[j / 3] * (tier == 1 ? 2 : 1);
            nonBossTotal += nonBossWeights[j];
        }
        const bool bossAvailable = std::any_of(bossWeights.begin(), bossWeights.end(), [](double w) { return w > 0; });
        const bool boss = bossAvailable && (nonBossTotal == 0.0 ? practiceBossFraction > 0.0
                                                              : std::bernoulli_distribution(practiceBossFraction)(rng));
        std::size_t index;
        if (boss) {
            const auto act = std::discrete_distribution<std::size_t>(bossWeights.begin(), bossWeights.end())(rng);
            index = act * 3 + 2;
            if (combatPool[index].empty()) return startSyntheticBoss(i, static_cast<int>(act) + 1, rng);
        } else {
            if (nonBossTotal == 0.0) return false;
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
        if (!envs[i].resetPractice(*snapshot->state, rng())) return false;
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
            envs[i].reset(seeds[i], asc, finalAct, chars[i], Env::randomStartCards(seeds[i], chars[i], startShare, startMax),
                          Env::randomStartThin(seeds[i], startShare, thinShare));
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
                        e.reset(nextSeed[i], asc, finalAct, chars[i],
                                Env::randomStartCards(nextSeed[i], chars[i], startShare, startMax),
                                Env::randomStartThin(nextSeed[i], startShare, thinShare));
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
                    d["practice"] = true;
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
        .def(py::init<int, int, int, std::int64_t, bool, bool, const py::object &, double, int, double, bool, int>(), py::arg("n"), py::arg("ascension"),
             py::arg("threads") = 1, py::arg("max_steps") = 0, py::arg("final_act") = true, py::arg("record") = true,
             py::arg("characters") = py::none(), py::arg("start_share") = 0.0, py::arg("start_max") = 0, py::arg("thin_share") = 0.0,
             py::arg("loop_cut") = false, py::arg("stall_turns") = 0)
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
}

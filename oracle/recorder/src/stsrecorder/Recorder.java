package stsrecorder;

import basemod.BaseMod;
import basemod.interfaces.PostInitializeSubscriber;
import com.badlogic.gdx.math.MathUtils;
import com.evacipated.cardcrawl.modthespire.lib.SpireInitializer;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.megacrit.cardcrawl.actions.AbstractGameAction;
import com.megacrit.cardcrawl.core.Settings;
import com.megacrit.cardcrawl.dungeons.AbstractDungeon;
import com.megacrit.cardcrawl.helpers.EventHelper;
import com.megacrit.cardcrawl.map.MapRoomNode;
import com.megacrit.cardcrawl.neow.NeowEvent;
import com.megacrit.cardcrawl.random.Random;
import com.megacrit.cardcrawl.rooms.AbstractRoom;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;

import java.lang.reflect.Field;
import java.lang.reflect.Modifier;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

@SpireInitializer
public class Recorder implements PostInitializeSubscriber {
    static final Logger logger = LogManager.getLogger(Recorder.class.getName());
    public static final int FORMAT = 2;

    static long commandsReceived = 0;
    static long commandsExecuted = 0;
    static String lastCommand = "";
    static RoutingRandom routing;
    static RoutingJavaRandom shuffleRouting;

    public static void initialize() {
        BaseMod.subscribe(new Recorder());
    }

    @Override
    public void receivePostInitialize() {
        routing = new RoutingRandom(MathUtils.random);
        MathUtils.random = routing;
        RoutingJavaRandom.install();
        shuffleRouting = RoutingJavaRandom.installed();
        logger.info("stsrecorder: MathUtils.random routed, " + routing.siteCount() + " unseeded gameplay sites");
    }

    static void onNewRun() {
        if (routing != null) routing.resetForRun(Settings.seed);
        if (shuffleRouting != null) shuffleRouting.resetForRun(Settings.seed);
        resetGameTips();
        Cheats.healsApplied = 0;
    }

    @SuppressWarnings("unchecked")
    static void resetGameTips() {
        try {
            Field f = com.megacrit.cardcrawl.helpers.GameTips.class.getDeclaredField("tips");
            f.setAccessible(true);
            ArrayList<String> tips = (ArrayList<String>) f.get(com.megacrit.cardcrawl.core.CardCrawlGame.tips);
            tips.clear();
            java.util.Collections.addAll(tips, com.megacrit.cardcrawl.core.CardCrawlGame.languagePack.getTutorialString("Random Tips").TEXT);
            java.util.Collections.addAll(tips, com.megacrit.cardcrawl.core.CardCrawlGame.languagePack.getTutorialString("PC Tips").TEXT);
            logger.info("stsrecorder: GameTips reset to " + tips.size() + " tips");
        } catch (ReflectiveOperationException e) {
            throw new RuntimeException("stsrecorder: cannot reset GameTips", e);
        }
    }

    static JsonObject rngState(Random r) {
        JsonObject o = new JsonObject();
        o.addProperty("counter", r.counter);
        o.addProperty("s0", Long.toString(r.random.getState(0)));
        o.addProperty("s1", Long.toString(r.random.getState(1)));
        return o;
    }

    static void addStaticRandoms(JsonObject out, Class<?> cls, String prefix) {
        for (Field f : cls.getDeclaredFields()) {
            if (!Modifier.isStatic(f.getModifiers()) || f.getType() != Random.class) continue;
            try {
                f.setAccessible(true);
                Random r = (Random) f.get(null);
                if (r != null) out.add(prefix + f.getName(), rngState(r));
            } catch (IllegalAccessException e) {
                out.addProperty(prefix + f.getName(), "unreadable");
            }
        }
    }

    static void addPity(JsonObject out, Class<?> cls) {
        for (Field f : cls.getDeclaredFields()) {
            int mod = f.getModifiers();
            String n = f.getName().toLowerCase(Locale.ROOT);
            if (!Modifier.isStatic(mod) || Modifier.isFinal(mod) || !f.getType().isPrimitive()) continue;
            if (!n.contains("chance") && !n.contains("blizz")) continue;
            try {
                f.setAccessible(true);
                Object v = f.get(null);
                String key = cls.getSimpleName() + "." + f.getName();
                if (v instanceof Float) {
                    out.addProperty(key, "f32:" + Integer.toHexString(Float.floatToRawIntBits((Float) v)));
                } else {
                    out.addProperty(key, String.valueOf(v));
                }
            } catch (IllegalAccessException e) {
                out.addProperty(cls.getSimpleName() + "." + f.getName(), "unreadable");
            }
        }
    }

    static JsonObject snapshot() {
        JsonObject rec = new JsonObject();
        rec.addProperty("format", FORMAT);
        rec.addProperty("commands_received", commandsReceived);
        rec.addProperty("commands_executed", commandsExecuted);
        rec.addProperty("last_command", lastCommand);
        rec.addProperty("seed", Settings.seed == null ? null : Long.toString(Settings.seed));
        rec.addProperty("basemod_fixes_enabled", basemod.BaseMod.fixesEnabled);
        rec.addProperty("frame_delta", com.badlogic.gdx.Gdx.graphics.getDeltaTime());
        rec.addProperty("cheat_heals", Cheats.healsApplied);
        rec.addProperty("playtime", com.megacrit.cardcrawl.core.CardCrawlGame.playtime);   // held at 0 (Patches.FreezePlaytime)
        if (AbstractDungeon.player != null) rec.addProperty("player_escape_timer", AbstractDungeon.player.escapeTimer);
        rec.add("pending_state_effects", StateEffects.pendingJson());
        // Keys and the burning elite (both shown to the player: top bar, map flame), for the policy's act 4 route.
        JsonObject keys = new JsonObject();
        keys.addProperty("ruby", Settings.hasRubyKey);
        keys.addProperty("emerald", Settings.hasEmeraldKey);
        keys.addProperty("sapphire", Settings.hasSapphireKey);
        rec.add("keys", keys);
        if (Settings.isFinalActAvailable && AbstractDungeon.map != null) {
            for (ArrayList<MapRoomNode> row : AbstractDungeon.map) {
                for (MapRoomNode n : row) {
                    if (n.hasEmeraldKey) {
                        JsonObject e = new JsonObject();
                        e.addProperty("x", n.x);
                        e.addProperty("y", n.y);
                        rec.add("emerald_node", e);
                    }
                }
            }
        }
        // Stance (shown on the player; CommunicationMod's state has no stance), for the Watcher policy's Wrath exit.
        if (AbstractDungeon.player != null && AbstractDungeon.player.stance != null) {
            rec.addProperty("stance", AbstractDungeon.player.stance.ID);
        }
        if (routing != null) {
            rec.addProperty("recorder_sites_count", routing.siteCount());
            rec.addProperty("recorder_sites_sha256", routing.sitesSha256);
        }

        JsonObject rng = new JsonObject();
        addStaticRandoms(rng, AbstractDungeon.class, "");
        if (NeowEvent.rng != null) rng.add("NeowEvent.rng", rngState(NeowEvent.rng));
        rec.add("rng", rng);

        JsonObject pity = new JsonObject();
        addPity(pity, AbstractDungeon.class);
        addPity(pity, AbstractRoom.class);
        addPity(pity, EventHelper.class);
        rec.add("pity", pity);

        if (AbstractDungeon.actionManager != null) {
            JsonArray q = new JsonArray();
            List<AbstractGameAction> actions = new ArrayList<>(AbstractDungeon.actionManager.actions);
            for (AbstractGameAction a : actions) q.add(a.getClass().getName());
            rec.add("action_queue", q);
            rec.addProperty("card_queue", AbstractDungeon.actionManager.cardQueue.size());
            rec.addProperty("monster_queue", AbstractDungeon.actionManager.monsterQueue.size());
        }

        if (routing != null) {
            rec.add("unseeded", routing.drainLog());
            rec.add("unseeded_stream", routing.routedState());
            // Diagnostic only (not canonical): unlisted non-cosmetic sites that drew from the global generator.
            rec.add("diag_unlisted_sites", routing.drainUnlisted());
        }
        if (shuffleRouting != null) rec.add("unseeded_collections", shuffleRouting.drainLog());
        return rec;
    }
}

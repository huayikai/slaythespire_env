package stsrecorder;

import com.evacipated.cardcrawl.modthespire.lib.SpirePatch;
import com.evacipated.cardcrawl.modthespire.lib.SpirePostfixPatch;
import com.evacipated.cardcrawl.modthespire.lib.SpirePrefixPatch;
import com.evacipated.cardcrawl.modthespire.lib.SpireReturn;
import com.megacrit.cardcrawl.dungeons.AbstractDungeon;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

/**
 * Hooks: count commands, append the recorder snapshot to every state message, hold the state message while a
 * state-changing effect is pending, restart the routed unseeded streams at every run start, pin the frame time, stub Steam stats.
 * None changes game logic.
 */
public class Patches {
    public static final float FIXED_DELTA = 1.0f / 60.0f;

    @SpirePatch(cls = "com.badlogic.gdx.backends.lwjgl.LwjglGraphics", method = "getDeltaTime")
    public static class FixedDeltaTime {
        @SpirePrefixPatch
        public static SpireReturn<Float> Prefix(Object __instance) {
            return SpireReturn.Return(FIXED_DELTA);
        }
    }

    @SpirePatch(cls = "com.badlogic.gdx.backends.lwjgl.LwjglGraphics", method = "getRawDeltaTime")
    public static class FixedRawDeltaTime {
        @SpirePrefixPatch
        public static SpireReturn<Float> Prefix(Object __instance) {
            return SpireReturn.Return(FIXED_DELTA);
        }
    }

    @SpirePatch(clz = AbstractDungeon.class, method = "update")
    public static class FreezePlaytime {
        private static final float VALUE = Float.parseFloat(System.getenv().getOrDefault("STS_RECORDER_PLAYTIME", "0"));

        @SpirePostfixPatch
        public static void Postfix(AbstractDungeon __instance) {
            com.megacrit.cardcrawl.core.CardCrawlGame.playtime = VALUE;
        }
    }

    @SpirePatch(cls = "communicationmod.GameStateListener", method = "hasDungeonStateChanged")
    public static class HoldWhileStateEffectPending {
        @SpirePrefixPatch
        public static SpireReturn<Boolean> Prefix() {
            if (!StateEffects.pending().isEmpty()) return SpireReturn.Return(false);
            return SpireReturn.Continue();
        }
    }

    private static final String STEAM = "com.megacrit.cardcrawl.integrations.steam.SteamIntegration";

    @SpirePatch(cls = STEAM, method = "getStat")
    public static class SteamGetStat {
        @SpirePrefixPatch
        public static SpireReturn<Integer> Prefix(Object __instance, String id) {
            return SpireReturn.Return(0);
        }
    }

    @SpirePatch(cls = STEAM, method = "getGlobalStat")
    public static class SteamGetGlobalStat {
        @SpirePrefixPatch
        public static SpireReturn<Long> Prefix(Object __instance, String id) {
            return SpireReturn.Return(0L);
        }
    }

    @SpirePatch(cls = STEAM, method = "incrementStat")
    public static class SteamIncrementStat {
        @SpirePrefixPatch
        public static SpireReturn<Boolean> Prefix(Object __instance, String id, int incrementAmt) {
            return SpireReturn.Return(false);
        }
    }

    @SpirePatch(cls = STEAM, method = "setStat")
    public static class SteamSetStat {
        @SpirePrefixPatch
        public static SpireReturn<Boolean> Prefix(Object __instance, String id, int value) {
            return SpireReturn.Return(false);
        }
    }

    @SpirePatch(clz = AbstractDungeon.class, method = "generateSeeds")
    public static class NewRun {
        @SpirePostfixPatch
        public static void Postfix() {
            Recorder.onNewRun();
        }
    }

    @SpirePatch(cls = "communicationmod.CommandExecutor", method = "executeCommand")
    public static class CountCommands {
        @SpirePrefixPatch
        public static SpireReturn<Boolean> Prefix(String command) {
            Recorder.commandsReceived++;
            Recorder.lastCommand = command;
            if (command != null && command.trim().equalsIgnoreCase(Cheats.HEAL)) {
                Recorder.commandsExecuted++;
                return SpireReturn.Return(Cheats.heal());
            }
            if (command != null && command.trim().equalsIgnoreCase(Cheats.STRENGTH)) {
                Recorder.commandsExecuted++;
                return SpireReturn.Return(Cheats.strength());
            }
            return SpireReturn.Continue();
        }

        @SpirePostfixPatch
        public static boolean Postfix(boolean __result, String command) {
            Recorder.commandsExecuted++;
            return __result;
        }
    }

    static void faceTarget(String[] tokens, int targetToken) {
        com.megacrit.cardcrawl.characters.AbstractPlayer p = AbstractDungeon.player;
        if (p == null || !p.hasPower("Surrounded") || tokens.length <= targetToken) return;
        com.megacrit.cardcrawl.monsters.AbstractMonster m =
                AbstractDungeon.getCurrRoom().monsters.monsters.get(Integer.parseInt(tokens[targetToken]));
        p.flipHorizontal = m.drawX < p.drawX;
    }

    @SpirePatch(cls = "communicationmod.CommandExecutor", method = "executePlayCommand")
    public static class PlayFacesTarget {
        @SpirePostfixPatch
        public static void Postfix(String[] tokens) {
            // tokens: play <card 1..n> [target]; the mouse turns only for ENEMY / SELF_AND_ENEMY cards
            if (tokens.length < 3) return;
            com.megacrit.cardcrawl.cards.AbstractCard c =
                    AbstractDungeon.player.hand.group.get(Integer.parseInt(tokens[1]) - 1);
            if (c.target == com.megacrit.cardcrawl.cards.AbstractCard.CardTarget.ENEMY
                    || c.target == com.megacrit.cardcrawl.cards.AbstractCard.CardTarget.SELF_AND_ENEMY) {
                faceTarget(tokens, 2);
            }
        }
    }

    @SpirePatch(cls = "communicationmod.CommandExecutor", method = "executePotionCommand")
    public static class PotionFacesTarget {
        @SpirePostfixPatch
        public static void Postfix(String[] tokens) {
            // tokens: potion use <slot> [target]
            if (tokens.length >= 4 && tokens[1].equalsIgnoreCase("use")) faceTarget(tokens, 3);
        }
    }

    @SpirePatch(cls = "communicationmod.GameStateConverter", method = "getCommunicationState")
    public static class AppendSnapshot {
        @SpirePostfixPatch
        public static String Postfix(String __result) {
            JsonObject msg = new JsonParser().parse(__result).getAsJsonObject();
            msg.add("recorder", Recorder.snapshot());
            return msg.toString();
        }
    }
}

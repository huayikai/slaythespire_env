package stsrecorder;

import com.google.gson.JsonArray;
import com.megacrit.cardcrawl.dungeons.AbstractDungeon;
import com.megacrit.cardcrawl.monsters.AbstractMonster;
import com.megacrit.cardcrawl.rooms.AbstractRoom;
import com.megacrit.cardcrawl.ui.buttons.PeekButton;
import com.megacrit.cardcrawl.vfx.AbstractGameEffect;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

public class StateEffects {
    static final Set<String> STATE_EFFECTS = new HashSet<>(Arrays.asList(
        "com.megacrit.cardcrawl.vfx.FastCardObtainEffect",
        "com.megacrit.cardcrawl.vfx.GainPennyEffect",
        "com.megacrit.cardcrawl.vfx.NecronomicurseEffect",
        "com.megacrit.cardcrawl.vfx.ObtainKeyEffect",
        "com.megacrit.cardcrawl.vfx.ObtainPotionEffect",
        "com.megacrit.cardcrawl.vfx.campfire.CampfireDigEffect",
        "com.megacrit.cardcrawl.vfx.campfire.CampfireSleepEffect",
        "com.megacrit.cardcrawl.vfx.campfire.CampfireSmithEffect",
        "com.megacrit.cardcrawl.vfx.campfire.CampfireTokeEffect",
        "com.megacrit.cardcrawl.vfx.cardManip.ExhaustCardEffect",
        "com.megacrit.cardcrawl.vfx.cardManip.ShowCardAndAddToDiscardEffect",
        "com.megacrit.cardcrawl.vfx.cardManip.ShowCardAndAddToDrawPileEffect",
        "com.megacrit.cardcrawl.vfx.cardManip.ShowCardAndAddToHandEffect",
        "com.megacrit.cardcrawl.vfx.cardManip.ShowCardAndObtainEffect",
        "com.megacrit.cardcrawl.vfx.combat.BattleStartEffect"));

    static final Set<String> WAIT_ON_SCREEN = new HashSet<>(Arrays.asList(
        "com.megacrit.cardcrawl.vfx.campfire.CampfireSmithEffect",
        "com.megacrit.cardcrawl.vfx.campfire.CampfireTokeEffect"));

    static void collect(List<String> out, List<AbstractGameEffect> effects) {
        if (effects == null) return;
        for (AbstractGameEffect e : new ArrayList<>(effects)) {
            if (e == null || e.isDone) continue;
            String name = e.getClass().getName();
            if (!STATE_EFFECTS.contains(name)) continue;
            if (AbstractDungeon.isScreenUp && WAIT_ON_SCREEN.contains(name)) continue;
            out.add(name);
        }
    }

    static void collectMonsterTimers(List<String> out) {
        if (AbstractDungeon.getCurrMapNode() == null || AbstractDungeon.getCurrRoom() == null) return;
        if (!roomUpdates()) return;
        if (AbstractDungeon.player != null && AbstractDungeon.player.escapeTimer != 0.0f) out.add("escaping:player");
        AbstractRoom room = AbstractDungeon.getCurrRoom();
        if (room.isBattleOver && room.phase == AbstractRoom.RoomPhase.COMBAT
                && (AbstractDungeon.actionManager.actions.isEmpty() || !AbstractDungeon.isScreenUp)) {
            out.add("battle_ending");
        }
        if (AbstractDungeon.getCurrRoom().monsters == null) return;
        if (AbstractDungeon.getCurrRoom().phase != AbstractRoom.RoomPhase.COMBAT) return;
        for (AbstractMonster m : new ArrayList<>(AbstractDungeon.getCurrRoom().monsters.monsters)) {
            if (m.isDying && !m.isDead) out.add("dying:" + m.id);
            if (m.escapeTimer != 0.0f && !m.escaped) out.add("escaping:" + m.id);
        }
    }

    static boolean roomUpdates() {
        switch (AbstractDungeon.screen) {
            case NONE:
            case NO_INTERACT:
            case FTUE:
            case BOSS_REWARD:
            case HAND_SELECT:
                return true;
            case GRID:
            case CARD_REWARD:
                return PeekButton.isPeeking;
            default:
                return false;
        }
    }

    static List<String> pending() {
        List<String> out = new ArrayList<>();
        collect(out, AbstractDungeon.effectList);
        collect(out, AbstractDungeon.effectsQueue);
        collect(out, AbstractDungeon.topLevelEffects);
        collect(out, AbstractDungeon.topLevelEffectsQueue);
        collectMonsterTimers(out);
        return out;
    }

    static JsonArray pendingJson() {
        JsonArray a = new JsonArray();
        for (String s : pending()) a.add(s);
        return a;
    }
}

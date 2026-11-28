package stsrecorder;

import com.megacrit.cardcrawl.dungeons.AbstractDungeon;

public class Cheats {
    public static final String HEAL = "rec_heal";
    public static final String STRENGTH = "rec_strength";
    public static final int STRENGTH_AMOUNT = 100;
    public static int healsApplied = 0;

    static boolean heal() {
        if (AbstractDungeon.player == null || AbstractDungeon.getCurrMapNode() == null) return false;
        AbstractDungeon.player.currentHealth = AbstractDungeon.player.maxHealth;
        AbstractDungeon.player.healthBarUpdatedEvent();
        healsApplied++;
        communicationmod.GameStateListener.registerStateChange();
        return true;
    }

    static boolean strength() {
        com.megacrit.cardcrawl.characters.AbstractPlayer p = AbstractDungeon.player;
        if (p == null || AbstractDungeon.getCurrMapNode() == null
                || AbstractDungeon.getCurrRoom().phase != com.megacrit.cardcrawl.rooms.AbstractRoom.RoomPhase.COMBAT) {
            return false;
        }
        com.megacrit.cardcrawl.powers.AbstractPower s = p.getPower("Strength");
        if (s != null) {
            s.stackPower(STRENGTH_AMOUNT);
            s.updateDescription();
        } else {
            p.powers.add(new com.megacrit.cardcrawl.powers.StrengthPower(p, STRENGTH_AMOUNT));
            java.util.Collections.sort(p.powers);
        }
        p.hand.applyPowers();
        communicationmod.GameStateListener.registerStateChange();
        return true;
    }
}

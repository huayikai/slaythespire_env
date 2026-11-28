package stsrecorder;

import com.badlogic.gdx.math.RandomXS128;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.megacrit.cardcrawl.core.Settings;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HashSet;
import java.util.Random;
import java.util.Set;
import java.util.TreeSet;

public class RoutingRandom extends RandomXS128 {
    static final long ROUTED_SALT = 0x5EED5EED5EED5EEDL;
    static final String[] COSMETIC_PREFIXES = {
        "com.megacrit.cardcrawl.vfx.", "com.megacrit.cardcrawl.scenes.", "com.megacrit.cardcrawl.audio.",
        "com.megacrit.cardcrawl.cutscenes.", "com.megacrit.cardcrawl.credits.", "com.badlogic.", "com.esotericsoftware.",
    };

    final RandomXS128 original;
    final Set<String> sites;
    final RandomXS128 routed = new RandomXS128(0L);
    String sitesSha256 = "";
    JsonArray log = new JsonArray();
    Set<String> unlisted = new TreeSet<>();

    RoutingRandom(Random original) {
        super(0L);
        this.original = original instanceof RandomXS128 ? (RandomXS128) original : new RandomXS128();
        this.sites = new HashSet<>();
        loadSites();
    }

    void loadSites() {
        String path = System.getenv("STS_RECORDER_SITES");
        if (path == null) throw new RuntimeException("stsrecorder: STS_RECORDER_SITES not set");
        try {
            byte[] bytes = Files.readAllBytes(Paths.get(path));
            StringBuilder hex = new StringBuilder();
            for (byte b : MessageDigest.getInstance("SHA-256").digest(bytes)) hex.append(String.format("%02x", b));
            sitesSha256 = hex.toString();
            for (String line : new String(bytes, StandardCharsets.UTF_8).split("\n")) {
                line = line.trim();
                if (!line.isEmpty() && !line.startsWith("#")) sites.add(line);
            }
        } catch (IOException | NoSuchAlgorithmException e) {
            throw new RuntimeException("stsrecorder: cannot read sites file " + path, e);
        }
    }

    int siteCount() {
        return sites.size();
    }

    static boolean isRngFrame(String cls) {
        return cls.equals(RoutingRandom.class.getName()) || cls.equals("com.badlogic.gdx.math.RandomXS128")
            || cls.equals("com.badlogic.gdx.math.MathUtils") || cls.equals("java.util.Random")
            || cls.equals("com.megacrit.cardcrawl.random.Random");
    }

    static String callSite() {
        for (StackTraceElement e : new Throwable().getStackTrace()) {
            if (!isRngFrame(e.getClassName())) return e.getClassName() + "." + e.getMethodName() + ":" + e.getLineNumber();
        }
        return "?";
    }

    static boolean cosmetic(String site) {
        for (String p : COSMETIC_PREFIXES) if (site.startsWith(p)) return true;
        return false;
    }

    /** Called at every run start (generateSeeds); before the first run the routed stream is XS128(0 ^ salt). */
    synchronized void resetForRun(Long seed) {
        routed.setSeed((seed == null ? 0L : seed) ^ ROUTED_SALT);
        log = new JsonArray();
    }

    @Override
    public synchronized long nextLong() {
        if (original == null) return super.nextLong();  // during super() construction
        String site = callSite();
        if (sites.contains(site)) {
            long v = routed.nextLong();
            JsonObject o = new JsonObject();
            o.addProperty("site", site);
            o.addProperty("raw", Long.toString(v));
            log.add(o);
            return v;
        }
        if (!cosmetic(site)) unlisted.add(site);
        return original.nextLong();
    }

    synchronized JsonArray drainLog() {
        JsonArray out = log;
        log = new JsonArray();
        return out;
    }

    synchronized JsonArray drainUnlisted() {
        JsonArray out = new JsonArray();
        for (String s : unlisted) out.add(s);
        unlisted = new TreeSet<>();
        return out;
    }

    synchronized JsonObject routedState() {
        JsonObject o = new JsonObject();
        o.addProperty("s0", Long.toString(routed.getState(0)));
        o.addProperty("s1", Long.toString(routed.getState(1)));
        return o;
    }
}

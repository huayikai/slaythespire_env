package stsrecorder;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;

import java.lang.reflect.Field;
import java.util.Collections;
import java.util.Random;

public class RoutingJavaRandom extends Random {
    static final long ROUTED_SALT = 0x0C011EC7105L;
    static final long MULT = 0x5DEECE66DL, ADD = 0xBL, MASK = (1L << 48) - 1;

    long lcg = (ROUTED_SALT ^ MULT) & MASK;
    JsonArray log = new JsonArray();

    static void install() {
        try {
            Field f = Collections.class.getDeclaredField("r");
            f.setAccessible(true);
            f.set(null, new RoutingJavaRandom());
        } catch (ReflectiveOperationException e) {
            throw new RuntimeException("stsrecorder: cannot route Collections.r", e);
        }
    }

    static String callSite() {
        for (StackTraceElement e : new Throwable().getStackTrace()) {
            String c = e.getClassName();
            if (!c.equals(RoutingJavaRandom.class.getName()) && !c.startsWith("java.util.")) {
                return c + "." + e.getMethodName() + ":" + e.getLineNumber();
            }
        }
        return "?";
    }

    @Override
    protected synchronized int next(int bits) {
        lcg = (lcg * MULT + ADD) & MASK;
        int v = (int) (lcg >>> (48 - bits));
        JsonObject o = new JsonObject();
        o.addProperty("site", callSite());
        o.addProperty("bits", bits);
        o.addProperty("v", v);
        log.add(o);
        return v;
    }

    /** Called at every run start: same scrambling as new java.util.Random(seed ^ salt). */
    synchronized void resetForRun(Long seed) {
        lcg = (((seed == null ? 0L : seed) ^ ROUTED_SALT) ^ MULT) & MASK;
        log = new JsonArray();
    }

    synchronized JsonArray drainLog() {
        JsonArray out = log;
        log = new JsonArray();
        return out;
    }

    static RoutingJavaRandom installed() {
        try {
            Field f = Collections.class.getDeclaredField("r");
            f.setAccessible(true);
            Object r = f.get(null);
            return r instanceof RoutingJavaRandom ? (RoutingJavaRandom) r : null;
        } catch (ReflectiveOperationException e) {
            return null;
        }
    }
}

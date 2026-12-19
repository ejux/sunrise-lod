package dev.sunriselab.parity;

import com.google.gson.JsonParser;
import com.mojang.authlib.properties.Property;
import com.mojang.datafixers.util.Either;
import java.io.PrintWriter;
import java.lang.reflect.Field;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.UUID;
import net.minecraft.core.BlockPos;
import net.minecraft.nbt.TagParser;
import net.minecraft.world.item.component.ResolvableProfile;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.entity.BlockEntity;
import net.minecraft.world.level.block.entity.SkullBlockEntity;

/**
 * Original oracle: what a player head's block entity keeps of its saved
 * "profile" NBT. Each case line is JSON with the profile as SNBT ("profile");
 * the head is loaded with BlockEntity.loadStatic, so SkullBlockEntity.loadAdditional
 * reads it with ResolvableProfile.CODEC through TagValueInput.read, which keeps an
 * error's partial value. Prints "null" when getOwnerProfile() is null, else
 * "static" or "dynamic" plus Dynamic's nameOrId ("name:..." or "id:<uuid>"), then
 * partialProfile().id() (the key of the DefaultPlayerSkin.get fallback that
 * PlayerSkinRenderCache.getOrDefault draws), then the first "textures" property
 * value of partialProfile() as its UTF-16 length and first 32 characters, or "-".
 */
public final class VanillaSkullProfileOracle {
    static final BlockPos POS = new BlockPos(0, 64, 0);

    @SuppressWarnings("unchecked")
    static String describe(ResolvableProfile profile) throws Exception {
        if (profile == null) return "null";
        String kind;
        if (profile instanceof ResolvableProfile.Dynamic dynamic) {
            Field field = ResolvableProfile.Dynamic.class.getDeclaredField("nameOrId");
            field.setAccessible(true);
            var key = (Either<String, UUID>) field.get(dynamic);
            kind = "dynamic " + key.map(name -> "name:" + name, id -> "id:" + id);
        } else {
            kind = "static";
        }
        Property textures = null;
        for (Property property : profile.partialProfile().properties().get("textures")) {
            textures = property;
            break;
        }
        String value = "-";
        if (textures != null) {
            String v = textures.value();
            value = v.length() + ":" + v.substring(0, Math.min(32, v.length()));
        }
        return kind + " partial=" + profile.partialProfile().id() + " textures=" + value;
    }

    static String load(String profile) throws Exception {
        String snbt = "{id:\"minecraft:skull\",x:0,y:64,z:0,profile:" + profile + "}";
        BlockEntity entity = BlockEntity.loadStatic(POS, Blocks.PLAYER_HEAD.defaultBlockState(),
            TagParser.parseCompoundFully(snbt), ParityData.access);
        if (!(entity instanceof SkullBlockEntity skull)) throw new IllegalStateException("no skull: " + snbt);
        return describe(skull.getOwnerProfile());
    }

    public static void main(String[] args) throws Exception {
        ParityData.init();
        try (var out = new PrintWriter(Files.newBufferedWriter(Path.of(args[1]), StandardCharsets.UTF_8));
             var lines = Files.lines(Path.of(args[0]))) {
            for (String line : (Iterable<String>) lines::iterator) {
                try {
                    out.println(load(JsonParser.parseString(line).getAsJsonObject().get("profile").getAsString()));
                } catch (Exception e) {
                    System.err.println(line + ": " + e);
                    out.println("error");
                }
            }
        }
    }
}

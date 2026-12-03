package io.github.zzuegg.brainiac.llm.bfcl;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** BFCL's {@code VehicleControlAPI}: a car's engine, doors, brakes, climate and navigation. */
final class VehicleApi extends Api {

    private static final double MAX_FUEL = 50;
    private static final double MIN_FUEL = 0.0;
    private static final double MILES_PER_GALLON = 20.0;

    private Py.Random random;
    private Object fuelLevel;
    private Object batteryVoltage;
    private Object engineState;
    private Object remainingUnlockedDoors;
    private Map<Object, Object> doorStatus;
    private Object acTemperature;
    private Object fanSpeed;
    private Object acMode;
    private Object humidityLevel;
    private Object headLightStatus;
    private Object parkingBrakeStatus;
    private Object parkingBrakeForce;
    private Object slopeAngle;
    private Object brakePedalStatus;
    private Object brakePedalForce;
    private Object distanceToNextVehicle;
    private Object cruiseStatus;
    private Object destination;
    private Object frontLeftTirePressure;
    private Object frontRightTirePressure;
    private Object rearLeftTirePressure;
    private Object rearRightTirePressure;
    private boolean longContext;

    VehicleApi() {
        super("startEngine(ignitionMode)", "fillFuelTank(fuelAmount)", "lockDoors(unlock, door)",
                "adjustClimateControl(temperature, unit='celsius', fanSpeed=50, mode='auto')",
                "get_outside_temperature_from_google()", "get_outside_temperature_from_weather_com()",
                "setHeadlights(mode)", "displayCarStatus(option)", "activateParkingBrake(mode)",
                "pressBrakePedal(pedalPosition)", "releaseBrakePedal()",
                "setCruiseControl(speed, activate, distanceToNextVehicle)", "get_current_speed()",
                "display_log(messages)", "estimate_drive_feasibility_by_mileage(distance)", "liter_to_gallon(liter)",
                "gallon_to_liter(gallon)", "estimate_distance(cityA, cityB)", "get_zipcode_based_on_city(city)",
                "set_navigation(destination)", "check_tire_pressure()", "find_nearest_tire_shop()");
    }

    @Override
    String name() {
        return "VehicleControlAPI";
    }

    @Override
    @SuppressWarnings("unchecked")
    void load(Map<String, Object> s, boolean longContext) {
        random = new Py.Random(Py.l(s.getOrDefault("random_seed", 141053L)));
        fuelLevel = scenario(s, "fuelLevel", 0.0);
        batteryVoltage = scenario(s, "batteryVoltage", 12.6);
        engineState = scenario(s, "engineState", "stopped");
        doorStatus = (Map<Object, Object>) scenario(s, "doorStatus", dict("driver", "unlocked", "passenger", "unlocked",
                "rear_left", "unlocked", "rear_right", "unlocked"));
        long locked = doorStatus.values().stream().filter("locked"::equals).count();
        remainingUnlockedDoors = 4 - locked;
        acTemperature = scenario(s, "acTemperature", 25.0);
        fanSpeed = scenario(s, "fanSpeed", 50L);
        acMode = scenario(s, "acMode", "auto");
        humidityLevel = scenario(s, "humidityLevel", 50.0);
        headLightStatus = scenario(s, "headLightStatus", "off");
        parkingBrakeStatus = scenario(s, "parkingBrakeStatus", "released");
        parkingBrakeForce = scenario(s, "parkingBrakeForce", 0.0);
        slopeAngle = scenario(s, "slopeAngle", 0.0);
        brakePedalStatus = scenario(s, "brakePedalStatus", "released");
        brakePedalForce = scenario(s, "brakePedalForce", 0.0);
        distanceToNextVehicle = scenario(s, "distanceToNextVehicle", 50.0);
        cruiseStatus = scenario(s, "cruiseStatus", "inactive");
        destination = scenario(s, "destination", "None");
        frontLeftTirePressure = scenario(s, "frontLeftTirePressure", 32.0);
        frontRightTirePressure = scenario(s, "frontRightTirePressure", 32.0);
        rearLeftTirePressure = scenario(s, "rearLeftTirePressure", 30.0);
        rearRightTirePressure = scenario(s, "rearRightTirePressure", 30.0);
        this.longContext = longContext;
    }

    @Override
    Map<String, Object> state() {
        Map<String, Object> s = new LinkedHashMap<>();
        s.put("fuelLevel", fuelLevel);
        s.put("batteryVoltage", batteryVoltage);
        s.put("engine_state", engineState);
        s.put("remainingUnlockedDoors", remainingUnlockedDoors);
        s.put("doorStatus", doorStatus);
        s.put("acTemperature", acTemperature);
        s.put("fanSpeed", fanSpeed);
        s.put("acMode", acMode);
        s.put("humidityLevel", humidityLevel);
        s.put("headLightStatus", headLightStatus);
        s.put("parkingBrakeStatus", parkingBrakeStatus);
        s.put("brakePedalStatus", brakePedalStatus);
        s.put("distanceToNextVehicle", distanceToNextVehicle);
        s.put("cruiseStatus", cruiseStatus);
        s.put("destination", destination);
        s.put("frontLeftTirePressure", frontLeftTirePressure);
        s.put("frontRightTirePressure", frontRightTirePressure);
        s.put("rearLeftTirePressure", rearLeftTirePressure);
        s.put("rearRightTirePressure", rearRightTirePressure);
        s.put("long_context", longContext);
        return s;
    }

    private static Map<String, Object> error(String message) {
        return dict("error", message);
    }

    private static boolean between(Object low, Object x, Object high) {
        return Py.compare(low, x) <= 0 && Py.compare(x, high) <= 0;
    }

    private static double toFloat(Object x) {
        if (x instanceof String s) {
            try {
                return Double.parseDouble(s.strip());
            } catch (NumberFormatException e) {
                throw new Py.Error("could not convert string to float: " + Py.repr(s));
            }
        }
        return Py.d(x);
    }

    @Override
    Object run(String method, Args a) {
        return switch (method) {
            case "startEngine" -> {
                Object mode = a.get("ignitionMode");
                if ("STOP".equals(mode)) {
                    engineState = "stopped";
                }
                if (Py.compare(remainingUnlockedDoors, 0L) > 0) {
                    List<String> unlocked = new ArrayList<>();
                    doorStatus.forEach((door, status) -> {
                        if ("unlocked".equals(status)) {
                            unlocked.add(Py.str(door));
                        }
                    });
                    yield error("All doors must be locked before starting the engine. Here are the unlocked doors: "
                            + String.join(", ", unlocked));
                }
                if (!"pressed".equals(brakePedalStatus)) {
                    yield error("Brake pedal needs to be pressed when starting the engine.");
                }
                if (!Py.eq(brakePedalForce, 1000.0)) {
                    yield error("Must press the brake fully before starting the engine.");
                }
                if (Py.compare(fuelLevel, MIN_FUEL) < 0) {
                    yield error("Fuel tank is empty.");
                }
                if ("START".equals(mode)) {
                    engineState = "running";
                } else {
                    yield error("Invalid ignition mode.");
                }
                yield dict("engineState", engineState, "fuelLevel", fuelLevel, "batteryVoltage", batteryVoltage);
            }
            case "fillFuelTank" -> {
                Object amount = a.get("fuelAmount");
                if (Py.compare(amount, 0L) < 0) {
                    yield error("Fuel amount cannot be negative.");
                }
                Object total = Py.add(fuelLevel, amount);
                if (Py.compare(total, (long) MAX_FUEL) > 0) {
                    yield error("Cannot fill gas above the tank capacity.");
                }
                if (Py.compare(total, MIN_FUEL) < 0) {
                    yield error("Fuel tank is empty. Min fuel level is 0 gallons.");
                }
                fuelLevel = total;
                yield dict("fuelLevel", fuelLevel);
            }
            case "lockDoors" -> {
                boolean unlock = Py.truthy(a.get("unlock"));
                String target = unlock ? "unlocked" : "locked";
                for (Object d : a.list("door")) {
                    if (!Py.has(doorStatus, d)) {
                        throw new Py.Error(Py.repr(d));   // KeyError
                    }
                    if (target.equals(Py.get(doorStatus, d))) {
                        continue;
                    }
                    doorStatus.put(d, target);
                    remainingUnlockedDoors = Py.add(remainingUnlockedDoors, unlock ? 1L : -1L);
                }
                yield dict("lockStatus", target, "remainingUnlockedDoors", remainingUnlockedDoors);
            }
            case "adjustClimateControl" -> {
                Object fan = a.get("fanSpeed");
                if (!between(0L, fan, 100L)) {
                    yield error("Fan speed must be between 0 and 100.");
                }
                Object temperature = a.get("temperature");
                acTemperature = temperature;
                if ("fahrenheit".equals(a.get("unit"))) {
                    acTemperature = Py.div(Py.mul(Py.sub(temperature, 32L), 5L), 9L);
                }
                fanSpeed = fan;
                acMode = a.get("mode");
                yield dict("currentACTemperature", temperature, "climateMode", acMode, "humidityLevel", humidityLevel);
            }
            case "get_outside_temperature_from_google" -> {
                double t = random.uniform(-10.0, 40.0);
                if (longContext) {
                    Map<Object, Object> weather = LongContext.map("LONG_WEATHER_EXTENSION");
                    weather.put("outsideTemperature", t);
                    yield weather;
                }
                yield dict("outsideTemperature", t);
            }
            case "get_outside_temperature_from_weather_com" -> dict("error", 404L);
            case "setHeadlights" -> {
                Object mode = a.get("mode");
                if (!List.of("on", "off", "auto").contains(mode)) {
                    yield error("Invalid headlight mode.");
                }
                headLightStatus = "on".equals(mode) ? "on" : "off";
                yield dict("headlightStatus", headLightStatus);
            }
            case "displayCarStatus" -> {
                Map<String, Object> status = new LinkedHashMap<>();
                if (longContext) {
                    status.put("metadata", LongContext.text("CAR_STATUS_METADATA_EXTENSION"));
                }
                switch (a.get("option") instanceof String o ? o : "") {
                    case "fuel" -> status.put("fuelLevel", fuelLevel);
                    case "battery" -> status.put("batteryVoltage", batteryVoltage);
                    case "doors" -> status.put("doorStatus", doorStatus);
                    case "climate" -> {
                        status.put("currentACTemperature", acTemperature);
                        status.put("fanSpeed", fanSpeed);
                        status.put("climateMode", acMode);
                        status.put("humidityLevel", humidityLevel);
                    }
                    case "headlights" -> status.put("headlightStatus", headLightStatus);
                    case "parkingBrake" -> {
                        status.put("parkingBrakeStatus", parkingBrakeStatus);
                        status.put("parkingBrakeForce", parkingBrakeForce);
                        status.put("slopeAngle", slopeAngle);
                    }
                    case "brakePedal" -> {
                        status.put("brakePedalStatus", brakePedalStatus);
                        status.put("brakePedalForce", brakePedalForce);
                    }
                    case "engine" -> status.put("engineState", engineState);
                    default -> status.put("error", "Invalid option");
                }
                yield status;
            }
            case "activateParkingBrake" -> {
                Object mode = a.get("mode");
                if (!"engage".equals(mode) && !"release".equals(mode)) {
                    yield error("Invalid mode");
                }
                boolean engage = "engage".equals(mode);
                parkingBrakeStatus = engage ? "engaged" : "released";
                parkingBrakeForce = engage ? 500.0 : 0.0;
                slopeAngle = 10.0;
                Map<String, Object> r = new LinkedHashMap<>();
                if (longContext) {
                    r.put("parkingBrakeInstruction", LongContext.text("PARKING_BRAKE_INSTRUCTION"));
                }
                r.put("parkingBrakeStatus", parkingBrakeStatus);
                r.put("_parkingBrakeForce", parkingBrakeForce);
                r.put("_slopeAngle", 10.0);
                yield r;
            }
            case "pressBrakePedal" -> {
                Object position = a.get("pedalPosition");
                if (!between(0L, position, 1L)) {
                    yield error("Pedal position must be between 0 and 1.");
                }
                if (Py.eq(position, 0L)) {
                    brakePedalStatus = "released";
                    brakePedalForce = 0.0;
                    yield dict("brakePedalStatus", "released", "brakePedalForce", 0.0);
                }
                Object force = Py.mul(position, 1000L);
                brakePedalStatus = "pressed";
                brakePedalForce = force;
                yield dict("brakePedalStatus", "pressed", "brakePedalForce", Py.d(force));
            }
            case "releaseBrakePedal" -> {
                brakePedalStatus = "released";
                brakePedalForce = 0.0;
                yield dict("brakePedalStatus", "released", "brakePedalForce", 0.0);
            }
            case "setCruiseControl" -> {
                double distance = toFloat(a.get("distanceToNextVehicle"));
                double speed = toFloat(a.get("speed"));
                if ("stopped".equals(engineState)) {
                    yield error("Start the engine before activating the cruise control.");
                }
                if (Py.truthy(a.get("activate"))) {
                    distanceToNextVehicle = distance;
                    if (speed < 0 || speed > 120 || speed % 5 != 0) {
                        yield error("Invalid speed");
                    }
                    cruiseStatus = "active";
                    yield dict("cruiseStatus", "active", "currentSpeed", speed, "distanceToNextVehicle", distance);
                }
                cruiseStatus = "inactive";
                distanceToNextVehicle = distance;
                yield dict("cruiseStatus", "inactive", "currentSpeed", speed, "distanceToNextVehicle", distance);
            }
            case "get_current_speed" -> dict("currentSpeed", random.uniform(0.0, 120.0));
            case "display_log" -> dict("log", a.get("messages"));
            case "estimate_drive_feasibility_by_mileage" ->
                    dict("canDrive", Py.compare(Py.mul(fuelLevel, MILES_PER_GALLON), a.get("distance")) >= 0);
            case "liter_to_gallon" -> dict("gallon", Py.mul(a.get("liter"), 0.264172));
            case "gallon_to_liter" -> dict("liter", Py.mul(a.get("gallon"), 3.78541));
            case "estimate_distance" -> {
                Object x = a.get("cityA");
                Object y = a.get("cityB");
                String[][] pairs = {{"83214", "74532", "750"}, {"56108", "62947", "320"}, {"71354", "83462", "450"},
                    {"47329", "52013", "290"}, {"69238", "51479", "630"}, {"94016", "83214", "980"},
                    {"94016", "94704", "600"}, {"94704", "08540", "2550"}, {"94016", "08540", "1950"},
                    {"62947", "47329", "1053"}, {"94016", "62947", "780"}, {"74532", "94016", "880"}};
                Map<String, Object> d = null;
                for (String[] p : pairs) {
                    if (p[0].equals(x) && p[1].equals(y) || p[1].equals(x) && p[0].equals(y)) {
                        d = dict("distance", Double.parseDouble(p[2]));
                        break;
                    }
                }
                if (d == null) {
                    d = error("distance not found in database.");
                }
                if (longContext) {
                    d.put("intermediaryCities", LongContext.get("INTERMEDIARY_CITIES"));
                }
                yield d;
            }
            case "get_zipcode_based_on_city" -> {
                Map<String, Object> zips = dict("Rivermist", "83214", "Stonebrook", "74532", "Maplecrest", "56108",
                        "Silverpine", "62947", "Shadowridge", "71354", "Sunset Valley", "83462", "Oakendale", "47329",
                        "Willowbend", "52013", "Crescent Hollow", "69238", "Autumnville", "51479", "San Francisco",
                        "94016");
                Object zip = Py.get(zips, a.get("city"));
                yield dict("zipcode", zip != null ? zip : "00000");
            }
            case "set_navigation" -> {
                destination = a.get("destination");
                yield dict("status", "Navigating to " + a.text("destination"));
            }
            case "check_tire_pressure" -> {
                Object sum = Py.add(Py.add(Py.add(frontLeftTirePressure, frontRightTirePressure), rearLeftTirePressure),
                        rearRightTirePressure);
                Object mean = Py.div(sum, 4L);
                Map<String, Object> status = dict("frontLeftTirePressure", frontLeftTirePressure,
                        "frontRightTirePressure", frontRightTirePressure, "rearLeftTirePressure", rearLeftTirePressure,
                        "rearRightTirePressure", rearRightTirePressure, "healthy_tire_pressure", between(30L, mean, 35L),
                        "car_info", longContext ? LongContext.text("CAR_STATUS_METADATA_EXTENSION") : new LinkedHashMap<>());
                yield status;
            }
            case "find_nearest_tire_shop" -> dict("shopLocation", "456 Oakwood Avenue, Rivermist, 83214");
            default -> throw new IllegalStateException(method);
        };
    }
}

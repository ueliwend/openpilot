using Cxx = import "/include/c++.capnp";
$Cxx.namespace("cereal");

@0xb526ba661d550a59;

# custom.capnp: a home for empty structs reserved for custom forks
# These structs are guaranteed to remain reserved and empty in mainline
# cereal, so use these if you want custom events in your fork.

# DO rename the structs
# DON'T change the identifier (e.g. @0x81c2f05a394cf4af)

struct ModularAssistiveDrivingSystem {
  state @0 :ModularAssistiveDrivingSystemState;
  enabled @1 :Bool;
  active @2 :Bool;
  available @3 :Bool;

  enum ModularAssistiveDrivingSystemState {
    disabled @0;
    paused @1;
    enabled @2;
    softDisabling @3;
    overriding @4;
  }
}

struct IntelligentCruiseButtonManagement {
  state @0 :IntelligentCruiseButtonManagementState;
  sendButton @1 :SendButtonState;
  vTarget @2 :Float32;

  enum IntelligentCruiseButtonManagementState {
    inactive @0;      # No button press or default state
    preActive @1;     # Pre-active state before transitioning to increasing or decreasing
    increasing @2;    # Increasing speed
    decreasing @3;    # Decreasing speed
    holding @4;       # Holding steady speed
  }

  enum SendButtonState {
    none @0;
    increase @1;
    decrease @2;
  }
}

# Same struct as Log.RadarState.LeadData
struct LeadData {
  dRel @0 :Float32;
  yRel @1 :Float32;
  vRel @2 :Float32;
  aRel @3 :Float32;
  vLead @4 :Float32;
  dPath @6 :Float32;
  vLat @7 :Float32;
  vLeadK @8 :Float32;
  aLeadK @9 :Float32;
  fcw @10 :Bool;
  status @11 :Bool;
  aLeadTau @12 :Float32;
  modelProb @13 :Float32;
  radar @14 :Bool;
  radarTrackId @15 :Int32 = -1;

  aLeadDEPRECATED @5 :Float32;
}

struct SelfdriveStateSP @0x81c2f05a394cf4af {
  mads @0 :ModularAssistiveDrivingSystem;
  intelligentCruiseButtonManagement @1 :IntelligentCruiseButtonManagement;
  buttonsPressed @2 :UInt16;
  buttonsReleaseToggle @3 :UInt16;

  enum AudibleAlert {
    none @0;

    engage @1;
    disengage @2;
    refuse @3;

    warningSoft @4;
    warningImmediate @5;

    prompt @6;
    promptRepeat @7;
    promptDistracted @8;

    # unused, these are reserved for upstream events so we don't collide
    reserved9 @9;
    reserved10 @10;
    reserved11 @11;
    reserved12 @12;
    reserved13 @13;
    reserved14 @14;
    reserved15 @15;
    reserved16 @16;
    reserved17 @17;
    reserved18 @18;
    reserved19 @19;
    reserved20 @20;
    reserved21 @21;
    reserved22 @22;
    reserved23 @23;
    reserved24 @24;
    reserved25 @25;
    reserved26 @26;
    reserved27 @27;
    reserved28 @28;
    reserved29 @29;
    reserved30 @30;

    promptSingleLow @31;
    promptSingleHigh @32;
  }
}

struct ModelManagerSP @0xaedffd8f31e7b55d {
  activeBundle @0 :ModelBundle;
  selectedBundle @1 :ModelBundle;
  availableBundles @2 :List(ModelBundle);

  struct DownloadUri {
    uri @0 :Text;
    sha256 @1 :Text;
  }

  enum DownloadStatus {
    notDownloading @0;
    downloading @1;
    downloaded @2;
    cached @3;
    failed @4;
    verifying @5;
  }

  struct DownloadProgress {
    status @0 :DownloadStatus;
    progress @1 :Float32;
    eta @2 :UInt32;
    speed @3 :Float32;
    canceling @4 :Bool;
    resuming @5 :Bool;
  }

  struct Chunk {
    fileName @0 :Text;
    sha256 @1 :Text;
  }

  struct Artifact {
    fileName @0 :Text;
    downloadUri @1 :DownloadUri;
    downloadProgress @2 :DownloadProgress;
    chunks @3 :List(Chunk);
  }

  struct Model {
    type @0 :Type;
    artifact @1 :Artifact;  # Main artifact
    metadata @2 :Artifact;  # Metadata artifact

    enum Type {
      supercombo @0;
      navigation @1;
      vision @2;
      policy @3;
      offPolicy @4;
      onPolicy @5;
      chunked @6;
    }
  }

  enum Runner {
    snpe @0;
    tinygrad @1;
    stock @2;
  }

  struct Override {
    key @0 :Text;
    value @1 :Text;
  }

  struct ModelBundle {
    index @0 :UInt32;
    internalName @1 :Text;
    displayName @2 :Text;
    models @3 :List(Model);
    status @4 :DownloadStatus;
    generation @5 :UInt32;
    environment @6 :Text;
    runner @7 :Runner;
    is20hz @8 :Bool;
    ref @9 :Text;
    minimumSelectorVersion @10 :UInt32;
    overrides @11 :List(Override);
  }
}

struct LongitudinalPlanSP @0xf35cc4560bbf6ec2 {
  longitudinalPlanSource @1 :LongitudinalPlanSource;
  smartCruiseControl @2 :SmartCruiseControl;
  speedLimit @3 :SpeedLimit;
  vTarget @4 :Float32;
  aTarget @5 :Float32;
  events @6 :List(OnroadEventSP.Event);
  e2eAlerts @7 :E2eAlerts;
  knownDistance @8 :KnownDistanceBrake;
  freeRoadPickup @9 :FreeRoadPickup;
  # Inster fault containment (task -1295-): add-ons switched off for this drive after an exception or a non-finite output
  # (plannerd's own names, radard's as "radard.<name>"; set only after a fault), and the number of cycles in which the planner
  # left out a non-finite term or replaced a non-finite output (0 = never)
  addOnsOff @10 :List(Text);
  planFaults @11 :UInt32;

  deprecated :group {
    dec @0 :DynamicExperimentalControlDEPRECATED;
  }

  struct DynamicExperimentalControlDEPRECATED {
    state @0 :DynamicExperimentalControlState;
    enabled @1 :Bool;
    active @2 :Bool;

    enum DynamicExperimentalControlState {
      acc @0;
      blended @1;
    }
  }

  struct SmartCruiseControl {
    vision @0 :Vision;
    map @1 :Map;

    struct Vision {
      state @0 :VisionState;
      vTarget @1 :Float32;
      aTarget @2 :Float32;
      currentLateralAccel @3 :Float32;
      maxPredictedLateralAccel @4 :Float32;
      enabled @5 :Bool;
      active @6 :Bool;
    }

    struct Map {
      state @0 :MapState;
      vTarget @1 :Float32;
      aTarget @2 :Float32;
      enabled @3 :Bool;
      active @4 :Bool;
    }

    enum VisionState {
      disabled @0; # System disabled or inactive.
      enabled @1; # No predicted substantial turn on vision range.
      entering @2; # A substantial turn is predicted ahead, adapting speed to turn comfort levels.
      turning @3; # Actively turning. Managing acceleration to provide a roll on turn feeling.
      leaving @4; # Road ahead straightens. Start to allow positive acceleration.
      overriding @5; # System overriding with manual control.
    }

    enum MapState {
      disabled @0; # System disabled or inactive.
      enabled @1; # No predicted substantial turn on map range.
      turning @2; # Actively turning. Managing acceleration to provide a roll on turn feeling.
      overriding @3; # System overriding with manual control.
    }
  }

  struct SpeedLimit {
    resolver @0 :Resolver;
    assist @1 :Assist;

    struct Resolver {
      speedLimit @0 :Float32;
      distToSpeedLimit @1 :Float32;
      source @2 :Source;
      speedLimitOffset @3 :Float32;
      speedLimitLast @4 :Float32;
      speedLimitFinal @5 :Float32;
      speedLimitFinalLast @6 :Float32;
      speedLimitValid @7 :Bool;
      speedLimitLastValid @8 :Bool;
    }

    struct Assist {
      state @0 :AssistState;
      enabled @1 :Bool;
      active @2 :Bool;
      vTarget @3 :Float32;
      aTarget @4 :Float32;
    }

    enum Source {
      none @0;
      car @1;
      map @2;
    }

    enum AssistState {
      disabled @0;
      inactive @1; # No speed limit set or not enabled by parameter.
      preActive @2;
      pending @3; # Awaiting new speed limit.
      adapting @4; # Reducing speed to match new speed limit.
      active @5; # Cruising at speed limit.
    }
  }

  enum LongitudinalPlanSource {
    cruise @0;
    sccVision @1;
    sccMap @2;
    speedLimitAssist @3;
  }

  struct E2eAlerts {
    greenLightAlert @0 :Bool;
    leadDepartAlert @1 :Bool;
  }

  struct FreeRoadPickup {      # Inster 4A-M (sunnypilot/selfdrive/controls/lib/free_road_pickup.py)
    enabled @0 :Bool;          # setting FreeRoadPickup
    open @1 :Bool;             # every gate has held for T_DWELL (1 s)
    closedGates @2 :UInt16;    # bit set = gate closed: 0 setting off, 1 not engaged, 2 gas, 3 speed band, 4 target speed reached,
                               # 5 lead in the last 5 s, 6 brake-press probability, 7 model request, 8 model's planned speed,
                               # 9 curve ahead, 10 map (roundabout / exit ahead or not known), 11 shouldStop,
                               # 12 known-distance target (roundabout / map curve) last cycle
    w @3 :Float32;             # 0..1 ramp
    extra @4 :Float32;         # m/s^2 added to the model term
    aMax @5 :Float32;          # m/s^2 profile ceiling at this speed (owner's profile capped by what the car can deliver)
    aProfile @6 :Float32;      # m/s^2 profile toward the target speed
    consent @7 :Float32;       # 0..1 from the model's request
    mapKnown @8 :Bool;         # position and lists usable
    roundaboutAhead @9 :Bool;  # on a mapped roundabout approach line
    exitAhead @10 :Bool;       # within a mapped motorway exit's window
  }

  # Inster: braking for targets at a known distance (option 2A) and the roundabout slowdown (option 1A)
  struct KnownDistanceBrake {
    active @0 :Bool;          # a target is followed (braking or holding)
    releasing @1 :Bool;       # targets ended, output ramps back
    candidate @2 :Bool;       # the rule is a candidate of the plan this cycle
    source @3 :KnownDistanceSource;   # the ruling target's source
    vTarget @4 :Float32;      # m/s
    distance @5 :Float32;     # m to the point (roundabout: the ring node)
    distanceEff @6 :Float32;  # m after the commands in flight and the remaining ramp-in
    aRequired @7 :Float32;    # m/s^2, positive = braking
    aCap @8 :Float32;         # m/s^2 strongest braking allowed now for the ruling target
    aOut @9 :Float32;         # m/s^2 the candidate (jerk-limited)
    late @10 :Bool;           # latched: A_COMF does not suffice
    roundabout @11 :Roundabout;
    mapCurve @12 :MapCurve;
    branch @13 :Text;         # plan / hold / release / off
    aWant @14 :Float32;       # m/s^2 the ruling target's command before the jerk limit
    othersMin @15 :Float32;   # m/s^2 lowest of the planner's other candidates
    runnerUpSource @16 :KnownDistanceSource;
    runnerUpA @17 :Float32;
    targets @18 :UInt16;      # targets known this cycle
    modelCurve @19 :ModelCurve;

    enum KnownDistanceSource {
      none @0;
      roundabout @1;
      mapCurve @2;
      modelCurve @3;          # curve speed from the driving model's path (Inster O5)
    }

    struct ModelCurve {
      vTarget @0 :Float32;      # m/s of the confirmed curve point ahead (0 = none)
      distance @1 :Float32;     # m to it
      vHere @2 :Float32;        # m/s curve speed of the model's present curvature (0 = straight)
    }

    struct Roundabout {
      state @0 :RoundaboutState;
      enabled @1 :Bool;         # setting RoundaboutSlowdown
      listLoaded @2 :Bool;
      listVersion @3 :Text;     # map release + roads.dat sha prefix
      ringId @4 :Int32;         # index in the list, -1 none
      entryIdx @5 :Int32;       # approach line index, -1 none
      lineClass @6 :Text;       # OSM highway class of the approach line
      ringRadius @7 :Float32;   # m
      distance @8 :Float32;     # m along the approach line to the ring node (advanced by wheel speed)
      distanceFix @9 :Float32;  # m from the last fix (age-corrected)
      lateralError @10 :Float32; # m
      headingError @11 :Float32; # deg
      lineFlag @12 :UInt8;      # 0 ok, 1 parallel road near, 2 parallel motorway / trunk near
      gpsAccuracy @13 :Float32; # VDOP of the fix (gpsLocation.verticalAccuracy; the fix gate), not metres
      gpsAge @14 :Float32;      # s since the fix was published (the fix latency of ~0.64 s comes on top)
      newFix @15 :Bool;
      jump @16 :Bool;           # fix rejected as a jump this cycle
      ambiguous @17 :Bool;      # two roundabouts match: no new match
      confirmFixes @18 :UInt8;
      lostFixes @19 :UInt8;
      odoNoFix @20 :Float32;    # m driven since the last usable fix
      ringDistance @21 :Float32; # m driven past the ring node
      announced @22 :Bool;      # message given for this roundabout
      messageGiveWay @23 :Bool; # "Roundabout: you give way" this cycle
      messageEnded @24 :Bool;   # "Roundabout slowdown ended" this cycle
      endReason @25 :RoundaboutEnd;
      pauses @26 :UInt8;        # gas presses that paused this roundabout's slowdown (gas = pause, not end)
      releaseNeed @27 :Float32; # m/s^2 needed to reach 16 km/h at the line at the last release (resumes up to 1.0)
    }

    enum RoundaboutState {
      off @0;
      idle @1;
      approach @2;
      ring @3;
      overridden @4;
      unavailable @5;
      confirming @6;
      paused @7;               # gas pressed during the approach: no target until the release
    }

    enum RoundaboutEnd {
      none @0;
      ringLeft @1;
      turnedOff @2;
      gas @3;
      positionLost @4;
      jump @5;
      fastRoadNear @6;
      disabled @7;
      gasNoResume @8;          # released too near the line or too fast to resume: the driver decides
    }

    struct MapCurve {
      vTarget @0 :Float32;      # m/s of the most binding map point (floor 20 km/h)
      distance @1 :Float32;     # m
      confirmed @2 :Bool;       # latched: the model's own path shows the curve near that distance
      modelCurvature @3 :Float32; # 1/m largest model curvature near that distance, -1 beyond its horizon
      points @4 :UInt16;
    }
  }
}

struct OnroadEventSP @0xda96579883444c35 {
  events @0 :List(Event);

  struct Event {
    name @0 :EventName;

    # event types
    enable @1 :Bool;
    noEntry @2 :Bool;
    warning @3 :Bool;   # alerts presented only when  enabled or soft disabling
    userDisable @4 :Bool;
    softDisable @5 :Bool;
    immediateDisable @6 :Bool;
    preEnable @7 :Bool;
    permanent @8 :Bool; # alerts presented regardless of openpilot state
    overrideLateral @10 :Bool;
    overrideLongitudinal @9 :Bool;
  }

  enum EventName {
    lkasEnable @0;
    lkasDisable @1;
    manualSteeringRequired @2;
    manualLongitudinalRequired @3;
    silentLkasEnable @4;
    silentLkasDisable @5;
    silentBrakeHold @6;
    silentWrongGear @7;
    silentReverseGear @8;
    silentDoorOpen @9;
    silentSeatbeltNotLatched @10;
    silentParkBrake @11;
    controlsMismatchLateral @12;
    hyundaiRadarTracksConfirmed @13;
    experimentalModeSwitchedDEPRECATED @14;
    wrongCarModeAlertOnly @15;
    pedalPressedAlertOnly @16;
    laneTurnLeft @17;
    laneTurnRight @18;
    speedLimitPreActive @19;
    speedLimitActive @20;
    speedLimitChanged @21;
    speedLimitPending @22;
    e2eChime @23;
    laneChangeRoadEdge @24;
    bigModelReady @25;
    roundaboutGiveWay @26;
    roundaboutSlowdownEnded @27;
    insterAddOnFault @28;
    insterPlanBlind @29;
  }
}

struct CarParamsSP @0x80ae746ee2596b11 {
  flags @0 :UInt32;        # flags for car specific quirks in sunnypilot
  safetyParam @1 : Int16;  # flags for sunnypilot's custom safety flags
  pcmCruiseSpeed @3 :Bool;
  intelligentCruiseButtonManagementAvailable @4 :Bool;
  enableGasInterceptor @5 :Bool;

  neuralNetworkLateralControl @2 :NeuralNetworkLateralControl;

  struct NeuralNetworkLateralControl {
    model @0 :Model;
    fuzzyFingerprint @1 :Bool;

    struct Model {
      path @0 :Text;
      name @1 :Text;
    }
  }
}

struct CarControlSP @0xa5cd762cd951a455 {
  mads @0 :ModularAssistiveDrivingSystem;
  params @1 :List(Param);
  leadOne @2 :LeadData;
  leadTwo @3 :LeadData;
  intelligentCruiseButtonManagement @4 :IntelligentCruiseButtonManagement;
  # Inster fault containment (inster-dev task controller-tuning 2026-12-23-04): controlsd's lateral add-ons switched off for this drive
  # after an exception or a non-finite value ("lateral": the Inster steering controller, stock v0 torque controller in its place;
  # "lateralStock": that fallback failed too, torque 0; "crawlPlan"); empty on a healthy drive. selfdrived shows insterAddOnFault
  insterAddOnsOff @5 :List(Text);

  struct Param {
    key @0 :Text;
    type @2 :ParamType;
    value @3 :Data;

    valueDEPRECATED @1 :Text; # The data type change may cause issues with backwards compatibility.
  }

  enum ParamType {
    string @0;
    bool @1;
    int @2;
    float @3;
    time @4;
    json @5;
    bytes @6;
  }
}

struct BackupManagerSP @0xf98d843bfd7004a3 {
  backupStatus @0 :Status;
  restoreStatus @1 :Status;
  backupProgress @2 :Float32;
  restoreProgress @3 :Float32;
  lastError @4 :Text;
  currentBackup @5 :BackupInfo;
  backupHistory @6 :List(BackupInfo);

  enum Status {
    idle @0;
    inProgress @1;
    completed @2;
    failed @3;
  }

  struct Version {
    major @0 :UInt16;
    minor @1 :UInt16;
    patch @2 :UInt16;
    build @3 :UInt16;
    branch @4 :Text;
  }

  struct MetadataEntry {
    key @0 :Text;
    value @1 :Text;
    tags @2 :List(Text);
  }

  struct BackupInfo {
    deviceId @0 :Text;
    version @1 :UInt32;
    config @2 :Text;
    isEncrypted @3 :Bool;
    createdAt @4 :Text;  # ISO timestamp
    updatedAt @5 :Text;  # ISO timestamp
    sunnypilotVersion @6 :Version;
    backupMetadata @7 :List(MetadataEntry);
  }
}

struct CarStateSP @0xb86e6369214c01c8 {
  speedLimit @0 :Float32;
}

struct LiveMapDataSP @0xf416ec09499d9d19 {
  speedLimitValid @0 :Bool;
  speedLimit @1 :Float32;
  speedLimitAheadValid @2 :Bool;
  speedLimitAhead @3 :Float32;
  speedLimitAheadDistance @4 :Float32;
  roadName @5 :Text;
  # Inster (Av plus): a mapped motorway exit within sunnypilot/mapd/motorway_exits.py WINDOW_M ahead on the car's carriageway,
  # by the side the exit leaves to (offline OSM exit list); distance to the nearest flagged exit node (m), 0 if none
  motorwayExitAheadLeft @6 :Bool;
  motorwayExitAheadRight @7 :Bool;
  motorwayExitDistance @8 :Float32;
}

struct ModelDataV2SP @0xa1680744031fdb2d {
  laneTurnDirection @0 :TurnDirection;
  leftLaneChangeEdgeBlock @1 :Bool;
  rightLaneChangeEdgeBlock @2 :Bool;
  blendfulCurvature @3 :Float32;
  blendfulTrust @4 :Float32;
  modelCurvature @5 :Float32;
  blendfulGoingAround @6 :Bool;
  blendfulLeftProb @7 :Float32;
  blendfulRightProb @8 :Float32;
  blendfulLaneWidth @9 :Float32;

  # @10-@96: right-line Blendful (A8) fields logged by the driven build 6469ef68e (13 Nov 2026, routes 0000001c-00000020),
  # moved to BlendfulInster in rev 7.1. Kept with their old types so those logs decode correctly; never written. Do not reuse.
  # Lists named "input" hold the four inputs in the order [left line, left edge, right line, right edge]; position lists hold
  # x = 0, 0.5 L, L, 1.5 L per input (L = max(1.5 v, 10 m)).
  deprecatedA8BlendfulMode @10 :UInt8;  # 0 off, 1 regular, 2 right line
  deprecatedA8BlendfulRightApplied @11 :Bool;
  deprecatedA8BlendfulRightGap @12 :Float32;  # g(v), m
  deprecatedA8BlendfulRightGapNow @13 :Float32;  # right wheel to the right reference now, m
  deprecatedA8BlendfulRightQuality @14 :Float32;  # q_R
  deprecatedA8BlendfulLeftRefQuality @15 :Float32;
  deprecatedA8BlendfulAuthority @16 :Float32;  # a
  deprecatedA8BlendfulAuthorityTarget @17 :Float32;  # a*
  deprecatedA8BlendfulFadeBend @18 :Float32;
  deprecatedA8BlendfulFadeYieldLeft @19 :Float32;
  deprecatedA8BlendfulFadeYieldRight @20 :Float32;
  deprecatedA8BlendfulFadeJump @21 :Float32;
  deprecatedA8BlendfulFadePlausibility @22 :Float32;
  deprecatedA8BlendfulFadeBlinker @23 :Float32;
  deprecatedA8BlendfulAwayCar @24 :Float32;  # car-referenced yield trigger quantity, m
  deprecatedA8BlendfulStrength @25 :Float32;  # s_R
  deprecatedA8BlendfulStrengthWeight @26 :Float32;  # w_c
  deprecatedA8BlendfulRightOnly @27 :Bool;  # right-only episode: q_R from line or edge with left line quality < 0.3
  deprecatedA8BlendfulCurveAccel @28 :Float32;  # |kappa_m| v^2, m/s^2
  deprecatedA8BlendfulYieldActive @29 :Bool;
  deprecatedA8BlendfulCapActive @30 :Bool;
  deprecatedA8BlendfulBoundActive @31 :Bool;
  deprecatedA8BlendfulKappaUp @32 :Float32;  # reference instance output (instantaneous)
  deprecatedA8BlendfulKappaRL @33 :Float32;  # right-line part, profile amplitude
  deprecatedA8BlendfulKappa0 @34 :Float32;  # delivered profile amplitude
  deprecatedA8BlendfulGainF @35 :Float32;
  deprecatedA8BlendfulProfileLength @36 :Float32;  # L_c, m
  deprecatedA8BlendfulProfileShift @37 :Float32;  # D, m
  deprecatedA8BlendfulFilterTime @38 :Float32;  # ms per frame, the four input filters only
  deprecatedA8BlendfulInputFiltered @39 :List(Float32);
  deprecatedA8BlendfulInputRaw @40 :List(Float32);
  deprecatedA8BlendfulFilterOffset @41 :List(Float32);  # filtered minus raw at x = L, per input
  deprecatedA8BlendfulInputConfidence @42 :List(Float32);
  deprecatedA8BlendfulInputState @43 :List(UInt8);  # bit 0 coasting, bit 1 re-initialised this frame
  deprecatedA8BlendfulCandidateConfidence @44 :List(Float32);  # c_i per input (hysteresis gate)
  deprecatedA8BlendfulCandidateWeight @45 :List(Float32);  # softmin weight w_i per input at x = L
  deprecatedA8BlendfulReference @46 :List(Float32);  # [left, right] reference at x = L
  deprecatedA8BlendfulTarget @47 :List(Float32);  # target lateral position per model x index (right line mode)
  deprecatedA8BlendfulJunctionEpisode @48 :Bool;
  deprecatedA8BlendfulJunctionCues @49 :UInt8;  # bit 0 widening in frame, 1 widening over time, 2 edge divergence, 3 gore / kink, 4 sharp bend
  deprecatedA8BlendfulJunctionCueValues @50 :List(Float32);  # [widening in frame m, width excess m, edge divergence m, edge angle deg, gore min separation m, kink deg, bend b]
  deprecatedA8BlendfulJunctionEpisodeDistance @51 :Float32;  # m since the episode started
  deprecatedA8BlendfulJunctionWidening @52 :Float32;  # the widening quantity of the episode end rule, m
  deprecatedA8BlendfulWidthMemory @53 :Float32;  # m (0 while not armed)
  deprecatedA8BlendfulWidthMemoryAge @54 :Float32;  # s since the last update
  deprecatedA8BlendfulWidthMemoryState @55 :UInt8;  # bit 0 armed, 1 stale, 2 measuring
  deprecatedA8BlendfulModelAloneTime @56 :Float32;  # s spent in junction episodes since the mode started
  deprecatedA8BlendfulJunctionEnded @57 :UInt8;  # 0 no end this frame, 1 quiet (2 s and 30 m), 2 widening gone (1 s), 3 maximum length (300 m)
  deprecatedA8BlendfulRoadClass @58 :UInt8;  # 0 edges only, 1 shared, 2 lanes, 3 motorway (hysteresis, 5 s dwell)
  deprecatedA8BlendfulFrameDt @59 :Float32;  # true model frame interval used by the filters and the target, s
  deprecatedA8BlendfulPlanSpeed @60 :Float32;  # the raw plan's own v_x(0), m/s
  deprecatedA8BlendfulTargetLag @61 :Float32;  # raw target minus rate-limited target at x = L, m
  deprecatedA8BlendfulDClipped @62 :Bool;  # the fitted amplitude was clipped at 1.0 m
  deprecatedA8BlendfulYieldSide @63 :Int8;  # capped obstacle side(s) while a no-growth phase runs: +1 right, -1 left, 2 both (side not yet known, or triggers disagree), 0 none
  deprecatedA8BlendfulYieldSource @64 :UInt8;  # reference of the endpoint-gap trigger: 0 plan alone, 1 right, 2 left
  deprecatedA8BlendfulYieldMoving @65 :Bool;  # a move to the right is on (running minimum)
  deprecatedA8BlendfulCapMemory @66 :Float32;  # toward-obstacle correction held at the no-growth point (1/m)
  deprecatedA8BlendfulUpdateTime @67 :Float32;  # ms, the whole Blendful update of this frame (reference, right-line instance, cap, limiter); 0 when it did not run
  deprecatedA8BlendfulNonFinite @68 :Bool;  # a non-finite input or result this frame: released toward 0, instances reset
  deprecatedA8BlendfulCentreSource @69 :UInt8;  # left-limit form: 0 midpoint of both references, 1 right reference, 2 left reference (0.5 / 0.4, 0.5 s dwell)
  # rev 6.5 final move-speed limit (B5 step 4b): values at x = L
  deprecatedA8BlendfulApproach @70 :Float32;  # weighted approach A to the right reference since the last reset, m
  deprecatedA8BlendfulGapReset @71 :Float32;  # G0, the gap to the right reference at the last reset (rebased by reference switches), m
  deprecatedA8BlendfulStartFollowsCar @72 :Bool;  # the start followed the car this frame (car moving left of -0.02 m/s and left of the right-line target, rev 6.10)
  deprecatedA8BlendfulMoveLimiting @73 :Bool;  # the 0.05 m/s limit binds somewhere in the window
  deprecatedA8BlendfulMoveReset @74 :UInt8;  # reset reasons this frame: bit 0 a = 0, 1 junction end, 2 yield end, 3 right reference regained, 4 mode on, 5 limiter created, 6 w <= 0
  deprecatedA8BlendfulSwitchPart @75 :Float32;  # switch part of the change of Y_R added to G0 this frame, m
  deprecatedA8BlendfulRotationScale @76 :UInt8;  # FILTER_ROTATION_SCALE: 0 design, 1 model_axis
  # radar right-side clearance check (B6a item 8)
  deprecatedA8BlendfulRadarHealthy @77 :Bool;  # f_radar = 1 (tracks fresh, no error flags, 1 s since they returned)
  deprecatedA8BlendfulRadarObjects @78 :UInt8;  # confirmed objects in the right corridor
  deprecatedA8BlendfulRadarMemory @79 :UInt8;  # of them remembered beside the car
  deprecatedA8BlendfulRadarMoving @80 :UInt8;  # of them classified moving (log only)
  deprecatedA8BlendfulRadarPopups @81 :UInt8;  # confirmed this frame less than 2 s ahead (log only)
  deprecatedA8BlendfulRadarNearest @82 :List(Float32);  # [x, y, clearance of the car's right side] of the corridor object with the largest deficit, m
  deprecatedA8BlendfulObjectBound @83 :Float32;  # held object bound T_obj (1000 = none)
  deprecatedA8BlendfulObjectBoundHold @84 :Float32;  # s since the object bound last fell
  deprecatedA8BlendfulObjectBoundActive @85 :Bool;
  deprecatedA8BlendfulClearanceDeficit @86 :Float32;  # d = m(v) - clearance at the centre limit, m (> 0 starts the clearance yield)
  deprecatedA8BlendfulClearanceYield @87 :Bool;
  deprecatedA8BlendfulClearanceMargin @88 :Float32;  # m(v) = g(v) + e(v), m
  deprecatedA8BlendfulRightBlindspot @89 :Bool;
  # rev 6.10 "Start and floor"
  deprecatedA8BlendfulDeliveredSource @90 :UInt8;  # right-line share delivered: 0 right-line correction, 1 Regular's (larger of, target left of the centre), 2 right-line (larger of)
  deprecatedA8BlendfulTargetMinusCentre @91 :Float32;  # T_RL - T_C' at x = L, m (< 0: the right-line target is left of the lane centre)
  # rev 6.12
  deprecatedA8BlendfulReseeded @92 :Bool;  # the start was re-seeded at the car this frame (once per reset, a at a steady a_cmd, B5 item 2)
  deprecatedA8BlendfulAuthorityLimited @93 :Bool;  # Regular delivered while T_RL is right of the centre for > 2 s (model pull; with blendfulDClipped, blendfulStrength)
  # hand-over to the model's path (owner 13 Nov 09:27): from the latch of Keep Right's own swerve trigger the whole correction goes to 0
  deprecatedA8BlendfulHandOver @94 :Bool;  # the hand-over is active this frame
  deprecatedA8BlendfulHandOverCorrection @95 :Float32;  # delivered correction c at the latch of the last hand-over, 1/m
  deprecatedA8BlendfulHandOverTime @96 :Float32;  # s from the latch of the last hand-over until c reached 0, or until the hand-over ended if earlier (then kept)

  # blind-spot hold (owner 21 Nov 2026): lamp on now or within BSM_HOLD_TIME after it went off (blocks a lane-change start that side)
  leftLaneChangeBlindspotBlock @97 :Bool;
  rightLaneChangeBlindspotBlock @98 :Bool;

  # fault containment (inster-dev task controller-tuning 2026-12-23-04): modeld's add-ons switched off for this drive after an exception
  # or a non-finite value ("keepRight", "keepRightLog"); empty on a healthy drive. selfdrived shows insterAddOnFault (visual only)
  insterAddOnsOff @99 :List(Text);


  enum TurnDirection {
    none @0;
    turnLeft @1;
    turnRight @2;
  }
}

struct CustomReserved10 @0xcb9fd56c7057593a {
}

struct CustomReserved11 @0xc2243c65e0340384 {
}

struct CustomReserved12 @0x9ccdc8676701b412 {
}

struct CustomReserved13 @0xcd96dafb67a082d0 {
}

struct CustomReserved14 @0xb057204d7deadf3f {
}

struct CustomReserved15 @0xbd443b539493bc68 {
}

struct CustomReserved16 @0xfc6241ed8877b611 {
}

struct CustomReserved17 @0xa30662f84033036c {
}

struct CustomReserved18 @0xc86a3d38d13eb3ef {
}

struct BlendfulInster @0xa4f1eb3323f5f582 {
  # Right-line Blendful (A8), its own message (rev 7.1: moved out of ModelDataV2SP, renumbered) (implementation round 3: renumbered without the fields of the never-driven first implementation).
  # Lists named "input" hold the four inputs in the order [left line, left edge, right line, right edge]; position lists hold
  # x = 0, 0.5 L, L, 1.5 L per input (L = max(1.5 v, 10 m)).
  blendfulMode @0 :UInt8;  # 0 off, 1 regular, 2 right line
  blendfulRightApplied @1 :Bool;
  blendfulRightGap @2 :Float32;  # g(v), m
  blendfulRightGapNow @3 :Float32;  # right wheel to the right reference now, m
  blendfulRightQuality @4 :Float32;  # q_R
  blendfulLeftRefQuality @5 :Float32;
  blendfulAuthority @6 :Float32;  # a (rev 9b: confidence part x event part, see blendful_right.py)
  blendfulAuthorityTarget @7 :Float32;  # a* (rev 9b: unfiltered confidence strength x event factors)
  blendfulFadeBend @8 :Float32;
  blendfulFadeYieldLeft @9 :Float32;
  blendfulFadeYieldRight @10 :Float32;  # rev 8: always 1 (the detector no longer fades the right-line share by a left-side cap)
  blendfulFadeJump @11 :Float32;
  blendfulFadePlausibility @12 :Float32;
  blendfulFadeBlinker @13 :Float32;
  blendfulAwayCar @14 :Float32;  # rev 7.1: the detector's swerve value |offset - usual| - curve allowance, m (was the endpoint gap)
  blendfulStrength @15 :Float32;  # s_R
  blendfulStrengthWeight @16 :Float32;  # w_c
  blendfulRightOnly @17 :Bool;  # right-only episode: q_R from line or edge with left line quality < 0.3
  blendfulCurveAccel @18 :Float32;  # |kappa_m| v^2, m/s^2
  blendfulYieldActive @19 :Bool;
  blendfulCapActive @20 :Bool;
  blendfulBoundActive @21 :Bool;
  blendfulKappaUp @22 :Float32;  # reference instance output (instantaneous)
  blendfulKappaRL @23 :Float32;  # right-line part, profile amplitude
  blendfulKappa0 @24 :Float32;  # delivered profile amplitude
  blendfulGainF @25 :Float32;
  blendfulProfileLength @26 :Float32;  # L_c, m
  blendfulProfileShift @27 :Float32;  # D, m
  blendfulFilterTime @28 :Float32;  # ms per frame, the four input filters only
  blendfulInputFiltered @29 :List(Float32);
  blendfulInputRaw @30 :List(Float32);
  blendfulFilterOffset @31 :List(Float32);  # filtered minus raw at x = L, per input
  blendfulInputConfidence @32 :List(Float32);
  blendfulInputState @33 :List(UInt8);  # bit 0 coasting, bit 1 re-initialised this frame
  blendfulCandidateConfidence @34 :List(Float32);  # c_i per input (left: hysteresis gate; right, rev 9: push factor linear in the confidence)
  blendfulCandidateWeight @35 :List(Float32);  # softmin weight w_i per input at x = L
  blendfulReference @36 :List(Float32);  # [left, right] reference at x = L
  blendfulTarget @37 :List(Float32);  # target lateral position per model x index (right line mode)
  blendfulJunctionEpisode @38 :Bool;
  blendfulJunctionCues @39 :UInt8;  # bit 0 widening in frame, 1 widening over time, 2 edge divergence, 3 gore / kink, 4 sharp bend
  blendfulJunctionCueValues @40 :List(Float32);  # [widening in frame m, width excess m, edge divergence m, edge angle deg, gore min separation m, kink deg, bend b]
  blendfulJunctionEpisodeDistance @41 :Float32;  # m since the episode started
  blendfulJunctionWidening @42 :Float32;  # the widening quantity of the episode end rule, m
  blendfulWidthMemory @43 :Float32;  # m (0 while not armed)
  blendfulWidthMemoryAge @44 :Float32;  # s since the last update
  blendfulWidthMemoryState @45 :UInt8;  # bit 0 armed, 1 stale, 2 measuring
  blendfulModelAloneTime @46 :Float32;  # s spent in junction episodes since the mode started
  blendfulJunctionEnded @47 :UInt8;  # 0 no end this frame, 1 quiet (2 s and 30 m), 2 widening gone (1 s), 3 maximum length (300 m)
  blendfulRoadClass @48 :UInt8;  # 0 edges only, 1 shared, 2 lanes, 3 motorway (hysteresis, 5 s dwell)
  blendfulFrameDt @49 :Float32;  # true model frame interval used by the filters and the target, s
  blendfulPlanSpeed @50 :Float32;  # the raw plan's own v_x(0), m/s
  blendfulTargetLag @51 :Float32;  # raw target minus rate-limited target at x = L, m
  blendfulDClipped @52 :Bool;  # the fitted amplitude was clipped at 1.0 m
  blendfulYieldSide @53 :Int8;  # capped obstacle side(s) while a no-growth phase runs: +1 right, -1 left, 2 both (side not yet known, or triggers disagree), 0 none
  blendfulYieldSource @54 :UInt8;  # reference of the endpoint-gap trigger: 0 plan alone, 1 right, 2 left
  blendfulYieldMoving @55 :Bool;  # unused since fix 1 (always false); was: a move to the right is on (running minimum of the endpoint gap)
  blendfulCapMemory @56 :Float32;  # toward-obstacle correction held at the no-growth point (1/m)
  blendfulUpdateTime @57 :Float32;  # ms, the whole Blendful update of this frame (reference, right-line instance, cap, limiter); 0 when it did not run
  blendfulNonFinite @58 :Bool;  # a non-finite input or result this frame: released toward 0, instances reset
  blendfulCentreSource @59 :UInt8;  # left-limit form: 0 midpoint of both references, 1 right reference, 2 left reference (0.5 / 0.4, 0.5 s dwell)
  # rev 6.5 final move-speed limit (B5 step 4b): values at x = L
  blendfulApproach @60 :Float32;  # weighted approach A to the right reference since the last reset, m
  blendfulGapReset @61 :Float32;  # G0, the gap to the right reference at the last reset (rebased by reference switches), m
  blendfulMoveLimiting @62 :Bool;  # the 0.05 m/s limit binds somewhere in the window
  blendfulMoveReset @63 :UInt8;  # reset reasons this frame: bit 0 a = 0, 1 junction end, 2 yield end, 3 right reference regained, 4 mode on, 5 limiter created, 6 w <= 0
  blendfulSwitchPart @64 :Float32;  # switch part of the change of Y_R added to G0 this frame, m
  blendfulRotationScale @65 :UInt8;  # FILTER_ROTATION_SCALE: 0 design, 1 model_axis
  # radar right-side clearance check (B6a item 8)
  blendfulRadarHealthy @66 :Bool;  # f_radar = 1 (tracks fresh, no error flags, 1 s since they returned)
  blendfulRadarObjects @67 :UInt8;  # confirmed objects in the right corridor
  blendfulRadarMemory @68 :UInt8;  # of them remembered beside the car
  blendfulRadarMoving @69 :UInt8;  # of them classified moving (rev 8: the object bound ignores them in the own lane)
  blendfulRadarPopups @70 :UInt8;  # confirmed this frame less than 2 s ahead (log only)
  blendfulRadarNearest @71 :List(Float32);  # [x, y, clearance of the car's right side] of the corridor object with the largest deficit, m
  blendfulObjectBound @72 :Float32;  # held object bound T_obj (1000 = none)
  blendfulObjectBoundHold @73 :Float32;  # s since the object bound last fell
  blendfulObjectBoundActive @74 :Bool;
  blendfulClearanceDeficit @75 :Float32;  # d = m(v) - clearance, m (> 0 starts the clearance yield); rev 8: from the car's actual position (was the centre limit)
  blendfulClearanceYield @76 :Bool;
  blendfulClearanceMargin @77 :Float32;  # m(v) = g(v) + e(v), m
  blendfulRightBlindspot @78 :Bool;
  # rev 6.10 "Start and floor"
  blendfulDeliveredSource @79 :UInt8;  # right-line share delivered: 0 right-line correction, 1 Regular's (larger of, target left of the centre), 2 right-line (larger of)
  blendfulTargetMinusCentre @80 :Float32;  # T_RL - T_C' at x = L, m (< 0: the right-line target is left of the lane centre)
  # rev 6.12
  blendfulAuthorityLimited @81 :Bool;  # Regular delivered while T_RL is right of the centre for > 2 s (model pull; with blendfulDClipped, blendfulStrength)
  # hand-over to the model's path (owner 13 Nov 09:27): from the latch of Keep Right's own swerve trigger the whole correction goes to 0
  blendfulHandOver @82 :Bool;  # the hand-over is active this frame
  blendfulHandOverCorrection @83 :Float32;  # delivered correction c at the latch of the last hand-over, 1/m
  blendfulHandOverTime @84 :Float32;  # s from the latch of the last hand-over until c reached 0, or until the hand-over ended if earlier (then kept)
  # rev 7 / 7.1: strength filter and the single detector
  blendfulStrengthFromConfidence @85 :Float32;  # a*_q = clip((q - 0.2) / 0.5, 0, 1) before the factors; rev 9b: q = q_R through its 5 s low-pass (the confidence part of a)
  blendfulDetectorOffset @86 :Float32;  # mean (plan_y - lane centre) over 1.4-1.6 s, our own estimated move subtracted, m
  blendfulDetectorUsual @87 :Float32;  # 10 s (20 s going around) low-pass of the offset, m
  blendfulDetectorOwnMove @88 :Float32;  # estimated sideways move from our correction (30 s high-pass), m; (1 - 0.35) of it is subtracted
  blendfulDetectorAway @89 :Float32;  # swerve minus the car-departure term, m (hand-over latch above the detector's upper level; rev 7.2: 0.2)
  # rev 8 (owner 15 Nov 2026; inster-dev results/2026-11-15_a8_rev8/DESIGN.md)
  blendfulDetectorStrength @90 :Float32;  # factor on the strength target from the detector's swerve value: 1 at <= lower level, 0 at >= upper level
  blendfulRadarBoundObjects @91 :UInt8;  # corridor objects the object bound counts (>= 10 cm inside the right reference, not moving (rev 9b: not the car ahead), confirmed for the bound)
  blendfulRadarTowardObjects @92 :UInt8;  # corridor objects moving sideways toward the lane (count for the clearance deficit from outside too)
  blendfulRadarNearestTowardSpeed @93 :Float32;  # sideways speed toward the lane of the object with the largest deficit, m/s (> 0 toward)
  blendfulDetectorGain @94 :Float32;  # rev 8 review B1 / S3: the detector factor through its own 1 s low-pass; multiplies Keep Right's share in Right line
  # rev 9 / 9b (owner 20 Nov 2026; inster-dev results/2026-11-20_a8_rev9b/DESIGN.md)
  blendfulRadarClearanceObjects @95 :UInt8;  # corridor objects the clearance deficit counts (lane obstacles and road users not ignored as the car ahead; objects moving toward the lane)
  blendfulRadarLeadObjects @96 :UInt8;  # corridor objects ignored as the car ahead in the own lane (moving, in the car's path, not near the right line, time to contact not under 4.5 s (released above 5.625 s for 1 s), not within 9 m (released beyond 11.25 m); car-ahead rule 22 Nov 2026, rev 9b before: not closed on, headway >= 2 s)
  blendfulRightLineHold @97 :Float32;  # factor holding the right reference at the right line where the line / edge blend lies outward of it (0 .. 1 from line confidence 0.3 .. 0.5)
  # Keep Right build 18 Dec 2026 (inster-dev results/2026-12-18_keep_right_build)
  blendfulRegularShare @98 :Float32;  # C2: factor on Regular's centring share in Right line (1 between two clear lines, 0 with a weak or missing line; 1 in the left blinker's hand-back)
  blendfulStartCentreCap @99 :Float32;  # A8: m of this frame's outward switch part NOT rebased into the move-speed limiter's start (it would have held the right-line target left of the centre limit; at L; 0 = none)
  blendfulDriverYield @100 :Float32;  # B3c: factor on Keep Right's share, 1 = no yield, 0 = given way to the driver's torque against its correction (two-stage filtered)
  blendfulDrawnTarget @101 :List(Float32);  # A8 (a): the target the delivered correction steers to, per model x index (Right line; the cyan line): blendfulTarget, or the centre limit where Regular's correction is delivered with the target left of it
  # Keep Right off on marked roads (owner 23 Dec 2026 11:54; inster-dev results/2026-12-23_kr_marked_road_gate)
  blendfulRoadGate @102 :Float32 = 1.0;  # factor g on Keep Right's share: 1 = Keep Right allowed, 0 = off (road with a centre line or motorway); distance fade; logs before the gate read 1
  blendfulRoadGateState @103 :UInt8;  # 0 Keep Right allowed, 1 switched off (the evidence integrator reached 1; back at 0)
  blendfulRoadGateEvidence @104 :Float32;  # the evidence integrator z, 0 = unmarked stretch .. 1 = marked stretch
  blendfulRoadGateFrame @105 :Float32;  # this frame's marked-road evidence (left inner line there x it bounds a lane), 0 .. 1
  blendfulRoadGateMap @106 :Bool;  # the map hint held this frame (mapd speed limit >= 100 km/h or a mapped motorway exit ahead)
}

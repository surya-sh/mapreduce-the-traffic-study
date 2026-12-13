# Python for the simulator, the learning methods, the MapReduce jobs (mrjob runs
# them on the Hadoop in hadoop.nix), the map demo, and the reference scripts in
# tests/ref. Also the pinned requirements.txt for people without Nix.
{ pkgs, lib, hadoop }:
let
  libraries =
    ps: with ps; [
      # Numerics and the cutting-plane / mixture methods
      numpy
      scipy
      cvxpy
      # Data: TLC parquet files, NYSDOT station statistics
      pandas
      pyarrow
      # Road network and the traffic assignment simulator
      networkx
      geopandas
      shapely
      # MapReduce jobs over Hadoop streaming
      mrjob
      # Plots and the map
      matplotlib
      folium
      # Notebooks and tests
      jupyterlab
      pytest
      requests
    ];

  # What MapReduce tasks run. YARN starts them with the system PATH, where
  # python3 is macOS's stub, so they get this Python by path.
  tasks = pkgs.python3.withPackages libraries;

  # The tasks' Python already has mrjob, and mrjob's own bundling of itself
  # fails on the store's 1970 timestamps.
  mrjobConf = (pkgs.formats.yaml { }).generate "mrjob.conf" {
    runners.hadoop = {
      python_bin = "${tasks}/bin/python3";
      bootstrap_mrjob = false;
      hadoop_bin = "${hadoop}/bin/hadoop";
      hadoop_streaming_jar = "${hadoop.unwrapped}/share/hadoop/tools/lib/hadoop-streaming-${hadoop.unwrapped.version}.jar";
    };
  };

  python = pkgs.python3.buildEnv.override {
    extraLibs = libraries pkgs.python3.pkgs;
    makeWrapperArgs = [
      "--set-default"
      "MRJOB_CONF"
      "${mrjobConf}"
    ];
  };

  # mrjob 0.7.4 still imports `pipes` and `distutils`, which Python 3.12+
  # dropped; nixpkgs adds the packages that bring them back, and pip users
  # need them too.
  pypi = ps: libraries ps ++ [ ps.standard-pipes ps.setuptools ];

  requirements = pkgs.writeText "requirements.txt" ''
    # Generated from nix/python.nix by `nix run .#write-requirements`; do not edit.
    # Pinned to nixpkgs, for Python ${pkgs.python3.version}:
    #   pip install -r requirements.txt
    ${lib.concatMapStrings (p: "${p.pname}==${p.version}\n") (pypi pkgs.python3.pkgs)}'';
in
{
  inherit python requirements;
}

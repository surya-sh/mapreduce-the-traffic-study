# A single-node (pseudo-distributed) Hadoop: HDFS on localhost:9000 and YARN
# running MapReduce. `hadoop-up` starts the four daemons in the background and
# `hadoop-down` stops them; nothing starts on its own. The configuration is in
# the store; HDFS blocks, logs and pids live under HADOOP_DATA, outside the repo.
# The default HADOOP_DATA is the same directory the original study used, so its
# HDFS (with the trips already loaded) carries over.
{ pkgs, lib }:
let
  unwrapped = pkgs.hadoop;

  # Renders { name = value; } as a Hadoop *-site.xml file.
  site =
    name: properties:
    pkgs.writeText name ''
      <?xml version="1.0"?>
      <configuration>
      ${lib.concatStrings (
        lib.mapAttrsToList (key: value: ''
          <property><name>${key}</name><value>${toString value}</value></property>
        '') properties
      )}</configuration>
    '';

  mapredHome = "HADOOP_MAPRED_HOME=${unwrapped}";

  conf = pkgs.runCommand "hadoop-conf" { } ''
    cp -r ${unwrapped}/etc/hadoop $out
    chmod -R u+w $out
    cp ${site "core-site.xml" { "fs.defaultFS" = "hdfs://localhost:9000"; }} $out/core-site.xml
    cp ${
      site "hdfs-site.xml" {
        "dfs.replication" = 1;
        # Expanded by Hadoop from the daemons' environment.
        "dfs.namenode.name.dir" = "file://\${env.HADOOP_DATA}/namenode";
        "dfs.datanode.data.dir" = "file://\${env.HADOOP_DATA}/datanode";
      }
    } $out/hdfs-site.xml
    cp ${
      site "mapred-site.xml" {
        "mapreduce.framework.name" = "yarn";
        "yarn.app.mapreduce.am.env" = mapredHome;
        "mapreduce.map.env" = mapredHome;
        "mapreduce.reduce.env" = mapredHome;
        "mapreduce.application.classpath" =
          "${unwrapped}/share/hadoop/mapreduce/*:${unwrapped}/share/hadoop/mapreduce/lib/*";
      }
    } $out/mapred-site.xml
    cp ${
      site "yarn-site.xml" {
        "yarn.nodemanager.aux-services" = "mapreduce_shuffle";
        # Room for many map tasks at once on a big laptop (the defaults allow 8 GB,
        # one or two 4 GB tasks): 96 GB and 16 cores. Python tasks map far more
        # virtual memory than they use, so only physical memory is checked.
        "yarn.nodemanager.resource.memory-mb" = 98304;
        "yarn.nodemanager.resource.cpu-vcores" = 16;
        "yarn.scheduler.maximum-allocation-mb" = 98304;
        "yarn.scheduler.maximum-allocation-vcores" = 16;
        "yarn.nodemanager.vmem-check-enabled" = "false";
        "yarn.nodemanager.env-whitelist" = lib.concatStringsSep "," [
          "JAVA_HOME"
          "HADOOP_COMMON_HOME"
          "HADOOP_HDFS_HOME"
          "HADOOP_CONF_DIR"
          "CLASSPATH_PREPEND_DISTCACHE"
          "HADOOP_YARN_HOME"
          "HADOOP_HOME"
          "HADOOP_MAPRED_HOME"
          "PATH"
          "LANG"
          "TZ"
        ];
      }
    } $out/yarn-site.xml
  '';

  dataDefault = "\${HADOOP_DATA:-\${XDG_STATE_HOME:-$HOME/.local/state}/mapreduce-the-traffic/hadoop}";

  # Hadoop's commands with this configuration and data directory set.
  hadoop = pkgs.symlinkJoin {
    name = "hadoop-${unwrapped.version}";
    paths = [ unwrapped ];
    nativeBuildInputs = [ pkgs.makeWrapper ];
    inherit (unwrapped) meta;
    passthru = { inherit unwrapped; };
    postBuild = ''
      for command in hadoop hdfs yarn mapred; do
        wrapProgram $out/bin/$command \
          --set HADOOP_CONF_DIR ${conf} \
          --run 'export HADOOP_DATA=${dataDefault}' \
          --run 'export HADOOP_LOG_DIR=$HADOOP_DATA/logs HADOOP_PID_DIR=$HADOOP_DATA/pids'
      done
    '';
  };

  hadoop-up = pkgs.writeShellApplication {
    name = "hadoop-up";
    runtimeInputs = [ hadoop pkgs.curl ];
    text = ''
      data=${dataDefault}
      if [ ! -d "$data/namenode/current" ]; then
        echo "Formatting a new HDFS in $data"
        hdfs namenode -format -nonInteractive -force
      fi
      hdfs --daemon start namenode
      hdfs --daemon start datanode
      yarn --daemon start resourcemanager
      yarn --daemon start nodemanager
      hdfs dfsadmin -safemode wait
      hdfs dfs -mkdir -p "/user/$USER"
      echo "HDFS: http://localhost:9870  YARN: http://localhost:8088  ('hadoop-down' stops them)"
    '';
  };

  hadoop-down = pkgs.writeShellApplication {
    name = "hadoop-down";
    runtimeInputs = [ hadoop ];
    text = ''
      yarn --daemon stop nodemanager || true
      yarn --daemon stop resourcemanager || true
      hdfs --daemon stop datanode || true
      hdfs --daemon stop namenode || true
    '';
  };
in
{
  inherit hadoop hadoop-up hadoop-down;
  jdk = unwrapped.jdk;
}

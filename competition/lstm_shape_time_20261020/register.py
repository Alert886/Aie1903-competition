"""Lock code and input bytes before any new DEV training."""
import runner as r


def main():
    assert not (r.ROOT/"protocol.json").exists(),"Already registered"
    checks=r.read(r.ROOT/"runs/cpu_checks.json")
    alignment=r.read(r.ROOT/"runs/alignment_cpu_checks.json")
    assert checks["passed"] and alignment["passed"]
    protocol=r.protocol()
    protocol["status"]="registered_before_new_DEV_training"
    r.write(r.ROOT/"protocol.json",protocol)
    refs={f"{path}/{origin}.npy":r.sha(r.PROJECT/path/f"{origin}.npy")
          for path in r.REFS.values() for origin in r.DEV}
    r.write(r.ROOT/"runs/registration.json",dict(protocol_sha256=r.sha(r.ROOT/"protocol.json"),
        sources=r.sources(),data=r.acc.Data().fingerprint,reference_DEV_hashes=refs,
        cpu_checks_sha256=r.sha(r.ROOT/"runs/cpu_checks.json"),
        alignment_checks_sha256=r.sha(r.ROOT/"runs/alignment_cpu_checks.json"),
        prior_inventory_sha256=r.sha(r.ROOT/"research/prior_inventory.json"),
        alignment_diagnostic_sha256=r.sha(r.ROOT/"research/alignment_diagnostic.json"),
        new_DEV_training_before_registration=False,new_DEV_scoring_before_registration=False,
        CONF_read=False))
    print({f:r.sha(r.ROOT/f) for f in ["protocol.json","runs/registration.json","runs/cpu_checks.json"]})


if __name__=="__main__":
    main()

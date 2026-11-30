# Development

## Set up a checkout

Source `develop.sh` to create and activate the editable virtual environment:

```shell
source develop.sh
```

The script must be sourced so its environment activation persists in the
current shell. Run `./lint.sh` for lint and use {doc}`testing` to choose a focused
or full pytest command. Contribution and pull-request expectations are in
[CONTRIBUTING.md](https://github.com/openvax/mhcflurry/blob/master/CONTRIBUTING.md).

(private-apis-and-fallback-cleanup)=
## Sharing helpers across modules

- Give a helper a public name and a one-sentence contract when another module
  needs it. Test it through the module that owns it.
- For an old import path, keep a thin re-export and test the documented entry
  point. Avoid replacing `sys.modules` or requiring two modules to be identical.
- A missing optional tool or hardware probe can use a documented fallback.
  Let invalid settings and broken imports raise an error that identifies the cause.
- When a test imports a private helper, decide whether it needs a public name
  or whether an existing public call can exercise the same behavior.

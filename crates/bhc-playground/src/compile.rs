//! Compiling a program to WebAssembly in the browser.
//!
//! The same front end, Core pipeline and WASM backend as `bhc --target=wasi`,
//! without the parts that need a filesystem or LLVM: a single module, no
//! imports from source files (standard modules resolve to bhc's builtins),
//! no CPP. The result is a WASI module the page runs with a small WASI shim.
//!
//! Errors are rendered as `bhc` prints them, with file, line, column, the
//! source line and the error code, so the page can link each code to its
//! explanation (`bhc_diagnostics::explain`).

use bhc_diagnostics::{CargoRenderer, Diagnostic, RenderConfig, SourceMap};
use bhc_hir::Module as HirModule;
use bhc_lower::LowerContext;
use bhc_session::{OptLevel, Profile};
use bhc_span::FileId;
use bhc_typeck::TypedModule;

/// The name compiled programs are reported under in diagnostics.
const FILE_NAME: &str = "Main.hs";

/// Why a program did not compile.
#[derive(Debug, Clone)]
pub struct CompileFailure {
    /// The phase that failed: `parse`, `rename`, `type`, `core` or `codegen`.
    pub phase: &'static str,
    /// The diagnostics, rendered as `bhc` renders them (no colour).
    pub rendered: String,
    /// The error codes among them (`E0001`, ...), in order, without repeats.
    pub codes: Vec<String>,
}

/// A compiled program.
#[derive(Debug, Clone)]
pub struct Compiled {
    /// The WASI module.
    pub wasm: Vec<u8>,
    /// Warnings, rendered as `bhc` renders them.
    pub warnings: String,
}

/// Compile `source`, a `Main` module, to a WASI module.
///
/// # Errors
///
/// A [`CompileFailure`] with the diagnostics of the first phase that failed.
pub fn compile_to_wasm(source: &str) -> Result<Compiled, CompileFailure> {
    // The WASM backend is built on the eager IO model; fix it before any
    // stage asks (it is read once per process).
    bhc_types::select_io_model_for_target(Some("wasm32-wasi"));

    let mut source_map = SourceMap::new();
    let file_id = source_map.add_file(FILE_NAME.to_string(), source.to_string());
    let render = |diagnostics: &[Diagnostic]| render_all(&source_map, diagnostics);
    let fail = |phase: &'static str, diagnostics: &[Diagnostic]| CompileFailure {
        phase,
        rendered: render(diagnostics),
        codes: codes_of(diagnostics),
    };

    // Parse
    let (maybe_module, parse_diagnostics) = bhc_parser::parse_module(source, file_id);
    let errors: Vec<Diagnostic> = parse_diagnostics
        .iter()
        .filter(|d| d.is_error())
        .cloned()
        .collect();
    let Some(ast) = maybe_module.filter(|_| errors.is_empty()) else {
        return Err(fail("parse", &errors));
    };

    // Rename (lower to HIR)
    let mut lower_ctx = LowerContext::with_builtins();
    let config = bhc_lower::LowerConfig {
        include_builtins: true,
        warn_unused: false,
        search_paths: vec![],
    };
    let hir = match bhc_lower::lower_module(&mut lower_ctx, &ast, &config) {
        Ok(hir) => hir,
        Err(e) => return Err(fail("rename", &e.diagnostics())),
    };

    // Type check, including that `main` is an IO action
    let typed = match type_check(&hir, file_id, &lower_ctx) {
        Ok(typed) => typed,
        Err(diagnostics) => return Err(fail("type", &diagnostics)),
    };
    let warnings = render(&typed.warnings);

    // Core, then the optimizer every bhc compile runs
    let mut core = core_lower(&hir, &lower_ctx, &typed).map_err(|message| CompileFailure {
        phase: "core",
        rendered: format!("error: {message}\n"),
        codes: Vec::new(),
    })?;
    let exported = hir
        .exports
        .as_ref()
        .map(|exports| exports.iter().map(|e| e.name).collect());
    bhc_core::pipeline::optimize_module(&mut core, OptLevel::default(), Profile::Default, exported);

    // WebAssembly, as the driver emits it for `--target=wasi`
    let wasm = emit_wasm(&core).map_err(|message| CompileFailure {
        phase: "codegen",
        rendered: format!("error: {message}\n"),
        codes: Vec::new(),
    })?;
    Ok(Compiled { wasm, warnings })
}

fn type_check(
    hir: &HirModule,
    file_id: FileId,
    lower_ctx: &LowerContext,
) -> Result<TypedModule, Vec<Diagnostic>> {
    let typed = bhc_typeck::type_check_module_with_imports(
        hir,
        file_id,
        Some(&lower_ctx.defs),
        &lower_ctx.interface_type_aliases,
        &bhc_typeck::ImportedClasses {
            classes: &lower_ctx.interface_classes,
            fundeps: Some(&lower_ctx.interface_class_fundeps),
            instances: &lower_ctx.interface_instances,
            record_field_types: Some(&lower_ctx.interface_record_field_types),
            assoc_type_eqs: &lower_ctx.interface_assoc_type_eqs,
        },
    )?;
    if let Some(diagnostic) = bhc_typeck::main_action_error(&typed, file_id) {
        return Err(vec![diagnostic]);
    }
    Ok(typed)
}

fn core_lower(
    hir: &HirModule,
    lower_ctx: &LowerContext,
    typed: &TypedModule,
) -> Result<bhc_core::CoreModule, String> {
    let def_map: bhc_hir_to_core::DefMap = lower_ctx
        .defs
        .iter()
        .map(|(def_id, info)| {
            (
                *def_id,
                bhc_hir_to_core::DefInfo {
                    id: *def_id,
                    name: info.name,
                },
            )
        })
        .collect();
    let mut schemes = typed.def_schemes.clone();
    for (def_id, info) in &lower_ctx.defs {
        if let Some(scheme) = &info.type_scheme {
            schemes.entry(*def_id).or_insert_with(|| scheme.clone());
        }
    }
    bhc_hir_to_core::lower_module_with_imports(
        hir,
        Some(&def_map),
        Some(&schemes),
        None,
        Some(&typed.expr_types),
        Some(&typed.resolved_expr_types),
        None,
        Some(&typed.type_aliases),
        Some(&typed.binder_types),
    )
    .map_err(|e| e.to_string())
}

fn emit_wasm(core: &bhc_core::CoreModule) -> Result<Vec<u8>, String> {
    let target = bhc_target::parse_triple("wasm32-unknown-wasi").map_err(|e| format!("{e:?}"))?;
    let config = bhc_wasm::WasmConfig::for_profile(Profile::Default);
    let mut module = bhc_wasm::WasmModule::new(core.name.as_str().to_string(), config, target);
    module.add_wasi_imports();
    let runtime = module.add_runtime_functions();
    let main = bhc_wasm::core_lower::lower_core_module(core, &mut module, &runtime)
        .map_err(|e| e.to_string())?;
    module.add_start_function(main, runtime.proc_exit_idx);
    module.to_wasm().map_err(|e| e.to_string())
}

fn render_all(source_map: &SourceMap, diagnostics: &[Diagnostic]) -> String {
    let renderer = CargoRenderer::with_config(
        source_map,
        RenderConfig {
            colors: false,
            ..RenderConfig::default()
        },
    );
    diagnostics
        .iter()
        .map(|d| renderer.render_to_string(d))
        .collect()
}

fn codes_of(diagnostics: &[Diagnostic]) -> Vec<String> {
    let mut codes: Vec<String> = Vec::new();
    for code in diagnostics.iter().filter_map(|d| d.code.clone()) {
        if !codes.contains(&code) {
            codes.push(code);
        }
    }
    codes
}

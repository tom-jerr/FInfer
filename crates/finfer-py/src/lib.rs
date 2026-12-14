//! Zero-libtorch PyO3 module `_finfer_core` for FInfer V2.

mod bindings;
mod ring_writer;

use finfer_core::abi::{PlanHeader, ABI_VERSION, PLAN_FIELD_ALIGN, PLAN_RING_SLOTS};
use pyo3::prelude::*;

use crate::bindings::PyEngineCore;

#[pymodule]
fn _finfer_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEngineCore>()?;
    m.add("ABI_VERSION", ABI_VERSION)?;
    m.add("PLAN_RING_SLOTS", PLAN_RING_SLOTS)?;
    m.add("PLAN_FIELD_ALIGN", PLAN_FIELD_ALIGN)?;
    m.add("PLAN_HEADER_BYTES", core::mem::size_of::<PlanHeader>())?;
    Ok(())
}

//! Safe RAII wrapper over DLL-owned CUDA page-locked (pinned) host memory.

use crate::error::BackendError;
use crate::loader::CapiVtable;
use crate::raw::{NinferError, NINFER_OK};
use std::ffi::c_void;
use std::marker::PhantomData;

pub struct PinnedHostBuf<T: Copy> {
    vtable: &'static CapiVtable,
    ptr: *mut T,
    len: usize,
    _marker: PhantomData<T>,
}

unsafe impl<T: Copy + Send> Send for PinnedHostBuf<T> {}
unsafe impl<T: Copy + Sync> Sync for PinnedHostBuf<T> {}

impl<T: Copy> PinnedHostBuf<T> {
    pub fn alloc(vtable: &'static CapiVtable, len: usize) -> Result<Self, BackendError> {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| BackendError::InvalidArgument("pinned allocation byte overflow".into()))?;
        let mut raw_ptr: *mut c_void = std::ptr::null_mut();
        let mut err = NinferError::default();
        let status = unsafe { (vtable.pinned_alloc)(bytes, &mut raw_ptr, &mut err) };
        if status != NINFER_OK {
            return Err(unsafe { vtable.take_error(status, &mut err) });
        }
        Ok(Self {
            vtable,
            ptr: raw_ptr as *mut T,
            len,
            _marker: PhantomData,
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl<T: Copy> Drop for PinnedHostBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { (self.vtable.pinned_free)(self.ptr as *mut c_void) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

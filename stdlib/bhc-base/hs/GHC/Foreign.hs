-- |
-- Module      : GHC.Foreign
-- Description : C strings in a given text encoding
-- License     : BSD-3-Clause
--
-- base's "GHC.Foreign": reading and writing C strings through a
-- 'TextEncoding''s codecs.
--
-- ==== __Complexity__
--
-- Each conversion is O(n) in the string's length and allocates buffers of
-- O(n).
module GHC.Foreign
  ( peekCString
  , peekCStringLen
  , withCString
  , withCStringLen
  , newCString
  , newCStringLen
  , withCStringsLen
  , charIsRepresentable
  ) where

import Data.Word (Word8)
import Foreign.C.String (CString, CStringLen)
import Foreign.Marshal.Alloc (mallocBytes)
import Foreign.Marshal.Utils (copyBytes)
import Foreign.Ptr (castPtr)
import Foreign.Storable (peekByteOff)
import GHC.IO.Buffer
import GHC.IO.Encoding.Types

-- | The characters of the NUL-terminated string, decoded.
peekCString :: TextEncoding -> CString -> IO String
peekCString enc p = do
  n <- nulAt 0
  peekCStringLen enc (p, n)
  where
    nulAt i = do
      b <- peekByteOff p i :: IO Word8
      if b == 0 then return i else nulAt (i + 1)

-- | The characters of the @n@ bytes, decoded.
peekCStringLen :: TextEncoding -> CStringLen -> IO String
peekCStringLen enc (p, n) = do
  decoder <- mkTextDecoder enc
  input <- newByteBuffer (max n 1) ReadBuffer
  withBuffer input (\dst -> copyBytes dst (castPtr p) n)
  output <- newCharBuffer (max n 1) WriteBuffer
  chars <- run decoder input {bufR = n} output
  close decoder
  return chars
  where
    run decoder input output = do
      (why, input', output') <- encode decoder input output
      out <- drain output'
      let output0 = output' {bufL = 0, bufR = 0}
      case why of
        InputUnderflow
          | isEmptyBuffer input' -> return out
          | otherwise -> do
              -- A sequence cut off at the end: as an invalid one.
              (input'', output'') <- recover decoder input' output0
              rest <- run decoder input'' output''
              return (out ++ rest)
        OutputUnderflow -> fmap (out ++) (run decoder input' output0)
        InvalidSequence -> do
          (input'', output'') <- recover decoder input' output0
          fmap (out ++) (run decoder input'' output'')

-- The characters a character buffer holds.
drain :: CharBuffer -> IO String
drain buf = go (bufL buf)
  where
    go i
      | i >= bufR buf = return []
      | otherwise = do
          (c, i') <- readCharBuf (bufRaw buf) i
          fmap (c :) (go i')

-- | The bytes the string encodes to, in a buffer whose bytes are followed
-- by a NUL.
encodeString :: TextEncoding -> String -> IO (Buffer Word8)
encodeString enc s = do
  encoder <- mkTextEncoder enc
  let n = length s
  input <- newCharBuffer (max n 1) ReadBuffer
  mapM_ (\(i, c) -> writeCharBuf (bufRaw input) i c) (zip [0 ..] s)
  output <- newByteBuffer (4 * n + 1) WriteBuffer
  output' <- run encoder input {bufR = n} output
  close encoder
  writeWord8Buf (bufRaw output') (bufR output') 0
  return output'
  where
    run encoder input output = do
      (why, input', output') <- encode encoder input output
      case why of
        InvalidSequence -> do
          (input'', output'') <- recover encoder input' output'
          run encoder input'' output''
        _ -> return output'

-- | Run an action with the encoded, NUL-terminated string.
withCString :: TextEncoding -> String -> (CString -> IO a) -> IO a
withCString enc s f = withCStringLen enc s (f . fst)

-- | Run an action with the encoded string and its length in bytes.
withCStringLen :: TextEncoding -> String -> (CStringLen -> IO a) -> IO a
withCStringLen enc s f = do
  buf <- encodeString enc s
  withBuffer buf (\p -> f (castPtr p, bufR buf))

-- | A new (malloc'd) encoded, NUL-terminated string.
newCString :: TextEncoding -> String -> IO CString
newCString enc s = fmap fst (newCStringLen enc s)

-- | A new (malloc'd) encoded string and its length in bytes.
newCStringLen :: TextEncoding -> String -> IO CStringLen
newCStringLen enc s = do
  buf <- encodeString enc s
  let n = bufR buf
  p <- mallocBytes (n + 1)
  withBuffer buf (\src -> copyBytes p src (n + 1))
  return (castPtr p, n)

-- | Run an action with each string encoded.
withCStringsLen :: TextEncoding -> [String] -> (Int -> [CStringLen] -> IO a) -> IO a
withCStringsLen enc strs f = go [] strs
  where
    go acc [] = f (length acc) (reverse acc)
    go acc (s : rest) = withCStringLen enc s (\cs -> go (cs : acc) rest)

-- | Whether the encoding can encode the character.
charIsRepresentable :: TextEncoding -> Char -> IO Bool
charIsRepresentable enc c = do
  encoder <- mkTextEncoder enc
  input <- newCharBuffer 1 ReadBuffer
  _ <- writeCharBuf (bufRaw input) 0 c
  output <- newByteBuffer 8 WriteBuffer
  (why, _, _) <- encode encoder input {bufR = 1} output
  return (why == InputUnderflow)

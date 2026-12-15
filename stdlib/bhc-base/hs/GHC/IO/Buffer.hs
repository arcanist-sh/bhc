-- |
-- Module      : GHC.IO.Buffer
-- Description : base's I/O buffers, as the text codecs see them
-- License     : BSD-3-Clause
--
-- A 'Buffer' is a block of elements in a 'ForeignPtr' with a read end
-- ('bufL') and a write end ('bufR'): the elements between them are the
-- buffer's contents. The text codecs of "GHC.IO.Encoding.Types" decode from
-- a byte buffer into a character buffer and encode the other way.
--
-- A character buffer stores each 'Char' as a 32-bit code point
-- ('charSize' is 4), as in GHC.
--
-- = Differences from base
--
-- bhc's handles are not built on these buffers; they exist for the code
-- that drives codecs itself (os-string, "GHC.Foreign").
module GHC.IO.Buffer
  ( -- * Buffers
    Buffer (..)
  , BufferState (..)
  , CharBuffer
  , CharBufElem
  , RawBuffer
  , RawCharBuffer
    -- * Creating
  , newBuffer
  , newByteBuffer
  , newCharBuffer
  , emptyBuffer
    -- * Queries
  , isEmptyBuffer
  , isFullBuffer
  , isFullCharBuffer
  , isWriteBuffer
  , bufferElems
  , bufferAvailable
  , charSize
    -- * Adjusting
  , bufferRemove
  , bufferAdjustL
  , bufferAdd
  , slideContents
    -- * Raw access
  , withBuffer
  , withRawBuffer
  , readWord8Buf
  , writeWord8Buf
  , readCharBuf
  , writeCharBuf
  , readCharBufPtr
  , writeCharBufPtr
  , peekCharBuf
  ) where

import Data.Word (Word32, Word8)
import Foreign.ForeignPtr (ForeignPtr, mallocForeignPtrBytes, withForeignPtr)
import Foreign.Marshal.Utils (moveBytes)
import Foreign.Ptr (Ptr, castPtr, plusPtr)
import Foreign.Storable (peekByteOff, peekElemOff, pokeByteOff, pokeElemOff)

-- | The storage of a buffer of @e@.
type RawBuffer e = ForeignPtr e

-- | The element of a character buffer.
type CharBufElem = Char

-- | The storage of a character buffer.
type RawCharBuffer = RawBuffer CharBufElem

-- | A buffer of characters.
type CharBuffer = Buffer Char

-- | Whether a buffer is being read from or written to.
data BufferState = ReadBuffer | WriteBuffer
  deriving (Eq, Show)

-- | A block of elements with a read end and a write end.
--
-- Invariants:
--
-- * @0 <= bufL <= bufR <= bufSize@
-- * the contents are the elements at @[bufL, bufR)@
data Buffer e = Buffer
  { bufRaw :: RawBuffer e
  , bufState :: BufferState
  , bufSize :: Int
  , bufOffset :: Word
  , bufL :: Int
  , bufR :: Int
  }

-- | The bytes one buffered 'Char' takes.
charSize :: Int
charSize = 4

-- | An empty buffer over the storage.
emptyBuffer :: RawBuffer e -> Int -> BufferState -> Buffer e
emptyBuffer raw size state =
  Buffer {bufRaw = raw, bufState = state, bufSize = size, bufOffset = 0, bufL = 0, bufR = 0}

-- | A new empty buffer of @n@ elements of @bytes@ bytes each.
newBuffer :: Int -> Int -> BufferState -> IO (Buffer e)
newBuffer bytes n state = do
  raw <- mallocForeignPtrBytes bytes
  return (emptyBuffer raw n state)

-- | A new empty byte buffer of @n@ bytes.
newByteBuffer :: Int -> BufferState -> IO (Buffer Word8)
newByteBuffer n = newBuffer n n

-- | A new empty character buffer of @n@ characters.
newCharBuffer :: Int -> BufferState -> IO CharBuffer
newCharBuffer n = newBuffer (n * charSize) n

-- | Whether the buffer holds nothing.
isEmptyBuffer :: Buffer e -> Bool
isEmptyBuffer buf = bufL buf == bufR buf

-- | Whether nothing more can be written to the buffer.
isFullBuffer :: Buffer e -> Bool
isFullBuffer buf = bufR buf == bufSize buf

-- | Whether a character buffer has no room for another character.
isFullCharBuffer :: Buffer e -> Bool
isFullCharBuffer buf = bufR buf + 1 >= bufSize buf

-- | Whether the buffer is being written to.
isWriteBuffer :: Buffer e -> Bool
isWriteBuffer buf = bufState buf == WriteBuffer

-- | The number of elements the buffer holds.
bufferElems :: Buffer e -> Int
bufferElems buf = bufR buf - bufL buf

-- | The number of elements that can still be written.
bufferAvailable :: Buffer e -> Int
bufferAvailable buf = bufSize buf - bufR buf

-- | The buffer with @n@ elements taken from its read end.
bufferRemove :: Int -> Buffer e -> Buffer e
bufferRemove n buf = bufferAdjustL (bufL buf + n) buf

-- | The buffer with its read end at @l@ (emptied when that is its write end).
bufferAdjustL :: Int -> Buffer e -> Buffer e
bufferAdjustL l buf
  | l == bufR buf = buf {bufL = 0, bufR = 0}
  | otherwise = buf {bufL = l}

-- | The buffer with @n@ more elements written.
bufferAdd :: Int -> Buffer e -> Buffer e
bufferAdd n buf = buf {bufR = bufR buf + n}

-- | Move a byte buffer's contents to its start.
slideContents :: Buffer Word8 -> IO (Buffer Word8)
slideContents buf = do
  let elems = bufferElems buf
  withRawBuffer (bufRaw buf) (\p -> moveBytes p (p `plusPtr` bufL buf) elems)
  return buf {bufL = 0, bufR = elems}

-- | Run an action with the address of the buffer's storage.
withBuffer :: Buffer e -> (Ptr e -> IO a) -> IO a
withBuffer buf = withForeignPtr (bufRaw buf)

-- | Run an action with the address of the storage.
withRawBuffer :: RawBuffer e -> (Ptr e -> IO a) -> IO a
withRawBuffer = withForeignPtr

-- | The byte at the index.
readWord8Buf :: RawBuffer Word8 -> Int -> IO Word8
readWord8Buf raw i = withForeignPtr raw (\p -> peekByteOff p i)

-- | Write the byte at the index.
writeWord8Buf :: RawBuffer Word8 -> Int -> Word8 -> IO ()
writeWord8Buf raw i w = withForeignPtr raw (\p -> pokeByteOff p i w)

-- | The character at the index, and the index after it.
readCharBuf :: RawCharBuffer -> Int -> IO (Char, Int)
readCharBuf raw i = withForeignPtr raw (\p -> readCharBufPtr (castPtr p) i)

-- | Write the character at the index; the index after it.
writeCharBuf :: RawCharBuffer -> Int -> Char -> IO Int
writeCharBuf raw i c = withForeignPtr raw (\p -> writeCharBufPtr (castPtr p) i c)

-- | The character at the index, and the index after it.
readCharBufPtr :: Ptr Word32 -> Int -> IO (Char, Int)
readCharBufPtr p i = do
  w <- peekElemOff p i
  return (toEnum (fromIntegral w), i + 1)

-- | Write the character at the index; the index after it.
writeCharBufPtr :: Ptr Word32 -> Int -> Char -> IO Int
writeCharBufPtr p i c = do
  pokeElemOff p i (fromIntegral (fromEnum c) :: Word32)
  return (i + 1)

-- | The character at the index.
peekCharBuf :: RawCharBuffer -> Int -> IO Char
peekCharBuf raw i = fmap fst (readCharBuf raw i)

{-# LANGUAGE MagicHash, UnboxedTuples #-}
-- ShortByteString as GHC's code uses it: the `SBS` constructor over a byte
-- array (a copying view in bhc), the operations bhc implements as the
-- strict ByteString ones, the list-based rest, Eq/Show/Semigroup/Monoid,
-- plus `assert`, Foreign.Marshal.Array and a Word8ArrayAs primop.
module Main where

import Control.Exception (assert)
import Data.ByteString.Short.Internal (ShortByteString (..))
import qualified Data.ByteString.Short as S
import Data.Word (Word16, Word8)
import Foreign.Marshal.Array (newArray0, peekArray, peekArray0, withArrayLen)
import GHC.Exts
import GHC.ST (ST (..), runST)

fromBytes :: [Word8] -> ShortByteString
fromBytes ws = runST (ST (\s0 -> case newByteArray# n s0 of
  (# s1, mba #) -> case fill mba 0 ws s1 of
    s2 -> case unsafeFreezeByteArray# mba s2 of
      (# s3, ba #) -> (# s3, SBS ba #)))
  where
    n = length ws
    fill _ _ [] s = s
    fill mba i (w : rest) s = fill mba (i + 1) rest (writeWord8Array# mba i w s)

inspect :: ShortByteString -> (Int, Word8, Word16)
inspect (SBS ba) = (sizeofByteArray# ba, indexWord8Array# ba 1, indexWord8ArrayAsWord16# ba 0)

main :: IO ()
main = do
  let s = fromBytes [104, 105, 33]
  print s
  print (inspect s)
  print (S.length s, S.unpack (S.take 2 s), S.last s, S.unpack (S.init s))
  print (s == S.pack [104, 105, 33], s /= s, S.null S.empty)
  print (S.unpack (s <> mempty <> S.pack [63]))
  print (S.isInfixOf (S.pack [105, 33]) s, S.stripSuffix (S.pack [33]) s)
  print (map S.unpack (S.split 105 s), S.uncons (S.pack [9]))
  print (assert (S.length s == 3) "ok")
  pairs <- withArrayLen [1, 2, 3 :: Int] (\n p -> fmap ((,) n) (peekArray n p))
  print pairs
  p <- newArray0 (0 :: Word8) [7, 8, 9]
  peekArray0 0 p >>= print

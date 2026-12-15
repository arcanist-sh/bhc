{-# LANGUAGE MagicHash, UnboxedTuples #-}
-- |
-- Module      : Data.ByteString.Short.View
-- Description : GHC's ShortByteString representation, as conversions
-- License     : BSD-3-Clause
--
-- In GHC a 'ShortByteString' wraps a byte array: @SBS :: ByteArray# ->
-- ShortByteString@ is its constructor, and code such as os-string builds
-- and takes apart short strings through it. bhc's 'ShortByteString' is a
-- strict 'Data.ByteString.ByteString' at run time instead, so @SBS@ is a
-- view: bhc-lower compiles the constructor to 'sbsFromByteArray#' and the
-- pattern to 'sbsToByteArray#'. Both copy the bytes, which is sound
-- because both representations are immutable.
--
-- An import of @Data.ByteString.Short@ or @Data.ByteString.Short.Internal@
-- also imports these (the companion imports of @bhc-lower@).
module Data.ByteString.Short.View
  ( -- * GHC's representation
    sbsFromByteArray#
  , sbsToByteArray#
  , createFromPtr
  , copyToPtr
    -- * C strings
  , packCString
  , packCStringLen
  , useAsCString
  , useAsCStringLen
    -- * Operations bhc has no strict builtin for
  , concat
  , splitAt
  , span
  , break
  , foldl
  , foldl'
  , foldl1
  , foldl1'
  , foldr
  , foldr'
  , foldr1
  , foldr1'
  , any
  , all
  , filter
  , partition
  , isInfixOf
  , intercalate
  , breakSubstring
  , stripPrefix
  , stripSuffix
  , elemIndex
  , elemIndices
  , findIndex
  , findIndices
  , count
  , find
  , dropWhile
  , dropWhileEnd
  , dropEnd
  , takeWhile
  , takeWhileEnd
  , takeEnd
  , spanEnd
  , breakEnd
  , split
  , splitWith
  , replicate
  , unfoldr
  , unfoldrN
  , uncons
  , unsnoc
  , indexMaybe
  , (!?)
  , isValidUtf8
  ) where

import Data.ByteString.Short (ShortByteString, fromShort, pack, unpack)
import qualified Data.List as List
import Prelude hiding
  ( all, any, break, concat, dropWhile, filter, foldl, foldl1, foldr, foldr1, replicate, span
  , splitAt, takeWhile
  )
import Data.ByteString.Unsafe (unsafeUseAsCStringLen)
import Data.Word (Word8)
import Foreign.C.String (CString, CStringLen)
import Foreign.Marshal.Alloc (allocaBytes)
import Foreign.Marshal.Utils (copyBytes)
import Foreign.Ptr (Ptr, castPtr, plusPtr)
import Foreign.Storable (peekByteOff, pokeByteOff)
import GHC.PrimState
import System.IO.Unsafe (unsafePerformIO)

-- | @SBS ba@: the bytes of the array, copied.
--
-- ==== __Complexity__
--
-- * Time: O(n)
-- * Space: O(n), one copy
sbsFromByteArray# :: ByteArray# -> ShortByteString
sbsFromByteArray# ba = unsafePerformIO (createFromPtr (byteArrayContents# ba) (sizeofByteArray# ba))
{-# NOINLINE sbsFromByteArray# #-}

-- | The pattern @SBS ba@: a new byte array holding a copy of the bytes.
--
-- ==== __Complexity__
--
-- * Time: O(n)
-- * Space: O(n), one copy
sbsToByteArray# :: ShortByteString -> ByteArray#
sbsToByteArray# sbs =
  unsafePerformIO
    ( unsafeUseAsCStringLen (fromShort sbs) (\(src, n) ->
        ioFromState# (\t0 -> case newByteArray# n t0 of
          (# t1, mba #) -> case copyAddrToByteArray# (castPtr src) mba 0 n t1 of
            t2 -> unsafeFreezeByteArray# mba t2))
    )
{-# NOINLINE sbsToByteArray# #-}

-- | A short string of the @n@ bytes at the address, copied.
createFromPtr :: Ptr a -> Int -> IO ShortByteString
createFromPtr p n = fmap pack (go (n - 1) [])
  where
    go :: Int -> [Word8] -> IO [Word8]
    go i acc
      | i < 0 = return acc
      | otherwise = do
          w <- peekByteOff p i
          go (i - 1) (w : acc)

-- | Copy @n@ bytes of the short string, from offset @off@, to the address.
copyToPtr :: ShortByteString -> Int -> Ptr a -> Int -> IO ()
copyToPtr sbs off dst n =
  unsafeUseAsCStringLen (fromShort sbs) (\(src, _) ->
    copyBytes (castPtr dst) (castPtr (src `plusPtr` off)) n)

-- ============================================================
-- Operations over the bytes as a list
-- ============================================================
--
-- bhc implements most of the short-string API as the strict ByteString
-- builtins (bhc_types::SHORT_BYTESTRING_STRICT_OPS); these have none, so
-- they go through the list of bytes. Each is O(n) in time and space.

-- The same function over the bytes.
viaList :: ([Word8] -> [Word8]) -> ShortByteString -> ShortByteString
viaList f = pack . f . unpack

concat :: [ShortByteString] -> ShortByteString
concat = pack . List.concatMap unpack

splitAt :: Int -> ShortByteString -> (ShortByteString, ShortByteString)
splitAt n s = let (a, b) = List.splitAt n (unpack s) in (pack a, pack b)

span :: (Word8 -> Bool) -> ShortByteString -> (ShortByteString, ShortByteString)
span p s = let (a, b) = List.span p (unpack s) in (pack a, pack b)

break :: (Word8 -> Bool) -> ShortByteString -> (ShortByteString, ShortByteString)
break p = span (not . p)

foldl :: (a -> Word8 -> a) -> a -> ShortByteString -> a
foldl f z = List.foldl f z . unpack

foldl' :: (a -> Word8 -> a) -> a -> ShortByteString -> a
foldl' f z = List.foldl' f z . unpack

foldl1 :: (Word8 -> Word8 -> Word8) -> ShortByteString -> Word8
foldl1 f = List.foldl1 f . unpack

foldl1' :: (Word8 -> Word8 -> Word8) -> ShortByteString -> Word8
foldl1' f s = case unpack s of
  w : ws -> List.foldl' f w ws
  [] -> errorWithoutStackTrace "Data.ByteString.Short.foldl1': empty ShortByteString"

foldr :: (Word8 -> a -> a) -> a -> ShortByteString -> a
foldr f z = List.foldr f z . unpack

foldr' :: (Word8 -> a -> a) -> a -> ShortByteString -> a
foldr' f z = List.foldl' (\acc w -> f w acc) z . List.reverse . unpack

foldr1 :: (Word8 -> Word8 -> Word8) -> ShortByteString -> Word8
foldr1 f = List.foldr1 f . unpack

foldr1' :: (Word8 -> Word8 -> Word8) -> ShortByteString -> Word8
foldr1' = foldr1

any :: (Word8 -> Bool) -> ShortByteString -> Bool
any p = List.any p . unpack

all :: (Word8 -> Bool) -> ShortByteString -> Bool
all p = List.all p . unpack

filter :: (Word8 -> Bool) -> ShortByteString -> ShortByteString
filter p = viaList (List.filter p)

partition :: (Word8 -> Bool) -> ShortByteString -> (ShortByteString, ShortByteString)
partition p s = let ws = unpack s in (pack (List.filter p ws), pack (List.filter (not . p) ws))

isInfixOf :: ShortByteString -> ShortByteString -> Bool
isInfixOf a b = List.any (List.isPrefixOf (unpack a)) (suffixes (unpack b))

-- Every suffix of the list, longest first, ending with the empty one.
suffixes :: [Word8] -> [[Word8]]
suffixes [] = [[]]
suffixes ws@(_ : rest) = ws : suffixes rest

intercalate :: ShortByteString -> [ShortByteString] -> ShortByteString
intercalate sep parts = pack (List.concat (go (List.map unpack parts)))
  where
    go [] = []
    go [x] = [x]
    go (x : xs) = x : unpack sep : go xs

-- | The part before the first occurrence of the pattern, and the rest
-- (starting with the pattern, or empty).
breakSubstring :: ShortByteString -> ShortByteString -> (ShortByteString, ShortByteString)
breakSubstring pat s = go [] (unpack s)
  where
    p = unpack pat
    go acc rest
      | List.isPrefixOf p rest || List.null rest = (pack (List.reverse acc), pack rest)
      | otherwise = go (List.head rest : acc) (List.tail rest)

stripPrefix :: ShortByteString -> ShortByteString -> Maybe ShortByteString
stripPrefix a b = fmap pack (dropPrefix (unpack a) (unpack b))

-- The rest of the list after the prefix, if it starts with it.
dropPrefix :: [Word8] -> [Word8] -> Maybe [Word8]
dropPrefix [] ys = Just ys
dropPrefix (x : xs) (y : ys) | x == y = dropPrefix xs ys
dropPrefix _ _ = Nothing

stripSuffix :: ShortByteString -> ShortByteString -> Maybe ShortByteString
stripSuffix a b =
  fmap (pack . List.reverse) (dropPrefix (List.reverse (unpack a)) (List.reverse (unpack b)))

elemIndex :: Word8 -> ShortByteString -> Maybe Int
elemIndex w = findIndex (== w)

elemIndices :: Word8 -> ShortByteString -> [Int]
elemIndices w = findIndices (== w)

findIndex :: (Word8 -> Bool) -> ShortByteString -> Maybe Int
findIndex p s = case findIndices p s of
  i : _ -> Just i
  [] -> Nothing

findIndices :: (Word8 -> Bool) -> ShortByteString -> [Int]
findIndices p s = [i | (w, i) <- List.zip (unpack s) [0 ..], p w]

count :: Word8 -> ShortByteString -> Int
count w = List.length . List.filter (== w) . unpack

find :: (Word8 -> Bool) -> ShortByteString -> Maybe Word8
find p s = case List.filter p (unpack s) of
  w : _ -> Just w
  [] -> Nothing

dropWhile :: (Word8 -> Bool) -> ShortByteString -> ShortByteString
dropWhile p = viaList (List.dropWhile p)

dropWhileEnd :: (Word8 -> Bool) -> ShortByteString -> ShortByteString
dropWhileEnd p = viaList (List.reverse . List.dropWhile p . List.reverse)

dropEnd :: Int -> ShortByteString -> ShortByteString
dropEnd n = viaList (\ws -> List.take (List.length ws - n) ws)

takeWhile :: (Word8 -> Bool) -> ShortByteString -> ShortByteString
takeWhile p = viaList (List.takeWhile p)

takeWhileEnd :: (Word8 -> Bool) -> ShortByteString -> ShortByteString
takeWhileEnd p = viaList (List.reverse . List.takeWhile p . List.reverse)

takeEnd :: Int -> ShortByteString -> ShortByteString
takeEnd n = viaList (\ws -> List.drop (List.length ws - n) ws)

spanEnd :: (Word8 -> Bool) -> ShortByteString -> (ShortByteString, ShortByteString)
spanEnd p s =
  let ws = unpack s
      suffix = List.reverse (List.takeWhile p (List.reverse ws))
   in (pack (List.take (List.length ws - List.length suffix) ws), pack suffix)

breakEnd :: (Word8 -> Bool) -> ShortByteString -> (ShortByteString, ShortByteString)
breakEnd p = spanEnd (not . p)

split :: Word8 -> ShortByteString -> [ShortByteString]
split w = splitWith (== w)

splitWith :: (Word8 -> Bool) -> ShortByteString -> [ShortByteString]
splitWith p s
  | List.null ws = []
  | otherwise = List.map pack (go ws)
  where
    ws = unpack s
    go xs = case List.break p xs of
      (a, []) -> [a]
      (a, _ : rest) -> a : go rest

replicate :: Int -> Word8 -> ShortByteString
replicate n w = pack (List.replicate n w)

unfoldr :: (a -> Maybe (Word8, a)) -> a -> ShortByteString
unfoldr f = pack . go
  where
    go x = case f x of
      Nothing -> []
      Just (w, x') -> w : go x'

unfoldrN :: Int -> (a -> Maybe (Word8, a)) -> a -> (ShortByteString, Maybe a)
unfoldrN n f = go n []
  where
    go 0 acc x = (pack (List.reverse acc), Just x)
    go i acc x = case f x of
      Nothing -> (pack (List.reverse acc), Nothing)
      Just (w, x') -> go (i - 1) (w : acc) x'

uncons :: ShortByteString -> Maybe (Word8, ShortByteString)
uncons s = case unpack s of
  [] -> Nothing
  w : ws -> Just (w, pack ws)

unsnoc :: ShortByteString -> Maybe (ShortByteString, Word8)
unsnoc s = case unpack s of
  [] -> Nothing
  ws -> Just (pack (List.init ws), List.last ws)

indexMaybe :: ShortByteString -> Int -> Maybe Word8
indexMaybe s i
  | i < 0 = Nothing
  | otherwise = case List.drop i (unpack s) of
      w : _ -> Just w
      [] -> Nothing

(!?) :: ShortByteString -> Int -> Maybe Word8
(!?) = indexMaybe

-- | Whether the bytes are well-formed UTF-8.
isValidUtf8 :: ShortByteString -> Bool
isValidUtf8 = go . unpack
  where
    go [] = True
    go (w : ws)
      | w < 0x80 = go ws
      | w >= 0xC2 && w < 0xE0 = continuation 1 ws
      | w >= 0xE0 && w < 0xF0 = continuation 2 ws
      | w >= 0xF0 && w < 0xF5 = continuation 3 ws
      | otherwise = False
    continuation :: Int -> [Word8] -> Bool
    continuation 0 ws = go ws
    continuation n (c : ws) | c >= 0x80 && c < 0xC0 = continuation (n - 1) ws
    continuation _ _ = False

-- | The bytes of the NUL-terminated string, copied.
packCString :: CString -> IO ShortByteString
packCString p = go 0
  where
    go n = do
      b <- peekByteOff p n :: IO Word8
      if b == 0 then createFromPtr p n else go (n + 1)

-- | The @n@ bytes at the address, copied.
packCStringLen :: CStringLen -> IO ShortByteString
packCStringLen (p, n) = createFromPtr p n

-- | Run an action with a NUL-terminated copy of the bytes.
useAsCString :: ShortByteString -> (CString -> IO a) -> IO a
useAsCString sbs f =
  allocaBytes (n + 1) (\p -> do
    copyToPtr sbs 0 p n
    pokeByteOff p n (0 :: Word8)
    f (castPtr p))
  where
    n = length (unpack sbs)

-- | Run an action with a copy of the bytes and their number.
useAsCStringLen :: ShortByteString -> (CStringLen -> IO a) -> IO a
useAsCStringLen sbs f =
  allocaBytes n (\p -> do
    copyToPtr sbs 0 p n
    f (castPtr p, n))
  where
    n = length (unpack sbs)

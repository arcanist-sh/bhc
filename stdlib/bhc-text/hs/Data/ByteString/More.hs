-- |
-- Module      : Data.ByteString.More
-- Description : The functions of Data.ByteString the builtin table lacks
-- License     : BSD-3-Clause
--
-- Written over the builtin operations. An import of "Data.ByteString" that
-- uses one of these names brings this module in.
module Data.ByteString.More
  ( all, any, (!?), indexMaybe, takeWhile, dropWhile, takeWhileEnd
  , dropWhileEnd, takeEnd, dropEnd, breakEnd, spanEnd, breakSubstring
  , isInfixOf, stripPrefix, stripSuffix, concatMap, copy, count, filter
  , partition, find, findIndex, findIndexEnd, findIndices, elemIndex
  , elemIndexEnd, elemIndices, notElem, foldr', foldl1, foldl1', foldr1
  , foldr1', maximum, minimum, group, groupBy, inits, tails, intercalate
  , intersperse, transpose, mapAccumL, mapAccumR, scanl, scanl1, scanr, scanr1
  , replicate, sort, split, splitWith, unfoldr, unfoldrN, zip, zipWith
  , packZipWith, unzip, interact, getContents, hPut, hPutStr, hPutNonBlocking
  , hGetSome, hGetNonBlocking, appendFile, fromStrict, toStrict, hGetLine
  , getLine, packCStringLen, packCString, useAsCStringLen, useAsCString
  ) where

import Prelude hiding
  ( all, any, takeWhile, dropWhile, concatMap, filter, notElem, foldl1, foldr1
  , maximum, minimum, scanl, scanl1, scanr, scanr1, replicate, zip, zipWith
  , unzip, interact, getContents, appendFile, getLine
  )
import Data.ByteString (ByteString)
import qualified Data.ByteString as B
import qualified Data.ByteString.Lazy as L (ByteString, fromStrict, hPutStr, toStrict)
import qualified Data.List
import Data.Word (Word8)
import Foreign.C.String (CString, CStringLen)
import Foreign.C.Types ()
import Foreign.Marshal.Alloc (allocaBytes)
import Foreign.Marshal.Array (lengthArray0, peekArray, pokeArray)
import Foreign.Ptr (castPtr)
import Foreign.Storable (pokeElemOff)
import qualified Prelude
import System.IO (Handle, IOMode (AppendMode), stdin, withBinaryFile)
import qualified System.IO

infixl 9 !?

-- | Whether every byte satisfies a predicate.
all :: (Word8 -> Bool) -> ByteString -> Bool
all p = B.foldr (\w r -> p w && r) True

any :: (Word8 -> Bool) -> ByteString -> Bool
any p = B.foldr (\w r -> p w || r) False

-- | The byte at an index, if there is one.
(!?) :: ByteString -> Int -> Maybe Word8
(!?) = indexMaybe

indexMaybe :: ByteString -> Int -> Maybe Word8
indexMaybe b i
  | i < 0 || i >= B.length b = Nothing
  | otherwise = Just (B.index b i)

-- | The index of the first byte at or after an index that satisfies a
-- predicate, or the length.
findFrom :: (Word8 -> Bool) -> ByteString -> Int -> Int
findFrom p b = go
  where
    n = B.length b
    go i
      | i >= n = n
      | p (B.index b i) = i
      | otherwise = go (i + 1)

-- The index after the last byte that satisfies a predicate, or 0.
afterLast :: (Word8 -> Bool) -> ByteString -> Int
afterLast p b = go (B.length b)
  where
    go i
      | i <= 0 = 0
      | p (B.index b (i - 1)) = i
      | otherwise = go (i - 1)

takeWhile :: (Word8 -> Bool) -> ByteString -> ByteString
takeWhile p b = B.take (findFrom (not . p) b 0) b

dropWhile :: (Word8 -> Bool) -> ByteString -> ByteString
dropWhile p b = B.drop (findFrom (not . p) b 0) b

takeWhileEnd :: (Word8 -> Bool) -> ByteString -> ByteString
takeWhileEnd p b = B.drop (afterLast (not . p) b) b

dropWhileEnd :: (Word8 -> Bool) -> ByteString -> ByteString
dropWhileEnd p b = B.take (afterLast (not . p) b) b

takeEnd :: Int -> ByteString -> ByteString
takeEnd n b = B.drop (B.length b - max 0 n) b

dropEnd :: Int -> ByteString -> ByteString
dropEnd n b = B.take (B.length b - max 0 n) b

-- | The longest suffix without the predicate, and what comes before it.
breakEnd :: (Word8 -> Bool) -> ByteString -> (ByteString, ByteString)
breakEnd p b = B.splitAt (afterLast p b) b

spanEnd :: (Word8 -> Bool) -> ByteString -> (ByteString, ByteString)
spanEnd p = breakEnd (not . p)

-- | The part before the first occurrence of a string, and the rest.
breakSubstring :: ByteString -> ByteString -> (ByteString, ByteString)
breakSubstring pat b = go 0
  where
    n = B.length b
    m = B.length pat
    go i
      | i + m > n = (b, B.empty)
      | B.take m (B.drop i b) == pat = B.splitAt i b
      | otherwise = go (i + 1)

isInfixOf :: ByteString -> ByteString -> Bool
isInfixOf pat b = B.null pat || not (B.null (snd (breakSubstring pat b)))

stripPrefix :: ByteString -> ByteString -> Maybe ByteString
stripPrefix p b
  | B.isPrefixOf p b = Just (B.drop (B.length p) b)
  | otherwise = Nothing

stripSuffix :: ByteString -> ByteString -> Maybe ByteString
stripSuffix s b
  | B.isSuffixOf s b = Just (dropEnd (B.length s) b)
  | otherwise = Nothing

concatMap :: (Word8 -> ByteString) -> ByteString -> ByteString
concatMap f b = B.concat (Prelude.map f (B.unpack b))

-- | A string of its own, not a piece of a larger one.
copy :: ByteString -> ByteString
copy b = B.concat [b, B.empty]

count :: Word8 -> ByteString -> Int
count w = B.foldl' (\n v -> if v == w then n + 1 else n) 0

filter :: (Word8 -> Bool) -> ByteString -> ByteString
filter p b = B.pack (Prelude.filter p (B.unpack b))

partition :: (Word8 -> Bool) -> ByteString -> (ByteString, ByteString)
partition p b = (filter p b, filter (not . p) b)

find :: (Word8 -> Bool) -> ByteString -> Maybe Word8
find p b = indexMaybe b (findFrom p b 0)

findIndex :: (Word8 -> Bool) -> ByteString -> Maybe Int
findIndex p b = case findFrom p b 0 of
  i | i < B.length b -> Just i
    | otherwise -> Nothing

findIndexEnd :: (Word8 -> Bool) -> ByteString -> Maybe Int
findIndexEnd p b = case afterLast p b of
  0 -> Nothing
  i -> Just (i - 1)

findIndices :: (Word8 -> Bool) -> ByteString -> [Int]
findIndices p b = go 0
  where
    n = B.length b
    go from = case findFrom p b from of
      i | i < n -> i : go (i + 1)
        | otherwise -> []

elemIndex :: Word8 -> ByteString -> Maybe Int
elemIndex w = findIndex (== w)

elemIndexEnd :: Word8 -> ByteString -> Maybe Int
elemIndexEnd w = findIndexEnd (== w)

elemIndices :: Word8 -> ByteString -> [Int]
elemIndices w = findIndices (== w)

notElem :: Word8 -> ByteString -> Bool
notElem w b = not (B.elem w b)

foldr' :: (Word8 -> a -> a) -> a -> ByteString -> a
foldr' f z b = Data.List.foldl' (flip f) z (Prelude.reverse (B.unpack b))

foldl1 :: (Word8 -> Word8 -> Word8) -> ByteString -> Word8
foldl1 f b = B.foldl f (B.head b) (B.tail b)

foldl1' :: (Word8 -> Word8 -> Word8) -> ByteString -> Word8
foldl1' f b = B.foldl' f (B.head b) (B.tail b)

foldr1 :: (Word8 -> Word8 -> Word8) -> ByteString -> Word8
foldr1 f b = B.foldr f (B.last b) (B.init b)

foldr1' :: (Word8 -> Word8 -> Word8) -> ByteString -> Word8
foldr1' f b = foldr' f (B.last b) (B.init b)

maximum :: ByteString -> Word8
maximum = foldl1' max

minimum :: ByteString -> Word8
minimum = foldl1' min

-- | Runs of equal bytes.
group :: ByteString -> [ByteString]
group = groupBy (==)

groupBy :: (Word8 -> Word8 -> Bool) -> ByteString -> [ByteString]
groupBy eq b
  | B.null b = []
  | otherwise = case B.splitAt (findFrom (not . eq (B.head b)) b 1) b of
      (run, rest) -> run : groupBy eq rest

inits :: ByteString -> [ByteString]
inits b = [B.take n b | n <- [0 .. B.length b]]

tails :: ByteString -> [ByteString]
tails b = [B.drop n b | n <- [0 .. B.length b]]

intercalate :: ByteString -> [ByteString] -> ByteString
intercalate sep bs = B.concat (Data.List.intersperse sep bs)

intersperse :: Word8 -> ByteString -> ByteString
intersperse w b = B.pack (Data.List.intersperse w (B.unpack b))

transpose :: [ByteString] -> [ByteString]
transpose bs = Prelude.map B.pack (Data.List.transpose (Prelude.map B.unpack bs))

mapAccumL :: (acc -> Word8 -> (acc, Word8)) -> acc -> ByteString -> (acc, ByteString)
mapAccumL f z b = case Data.List.mapAccumL f z (B.unpack b) of
  (acc, ws) -> (acc, B.pack ws)

mapAccumR :: (acc -> Word8 -> (acc, Word8)) -> acc -> ByteString -> (acc, ByteString)
mapAccumR f z b = case Data.List.mapAccumR f z (B.unpack b) of
  (acc, ws) -> (acc, B.pack ws)

scanl :: (Word8 -> Word8 -> Word8) -> Word8 -> ByteString -> ByteString
scanl f z b = B.pack (Prelude.scanl f z (B.unpack b))

scanl1 :: (Word8 -> Word8 -> Word8) -> ByteString -> ByteString
scanl1 f b = B.pack (Prelude.scanl1 f (B.unpack b))

scanr :: (Word8 -> Word8 -> Word8) -> Word8 -> ByteString -> ByteString
scanr f z b = B.pack (Prelude.scanr f z (B.unpack b))

scanr1 :: (Word8 -> Word8 -> Word8) -> ByteString -> ByteString
scanr1 f b = B.pack (Prelude.scanr1 f (B.unpack b))

replicate :: Int -> Word8 -> ByteString
replicate n w = B.pack (Prelude.replicate n w)

sort :: ByteString -> ByteString
sort b = B.pack (Data.List.sort (B.unpack b))

-- | The pieces between the bytes equal to the given one.
split :: Word8 -> ByteString -> [ByteString]
split w = splitWith (== w)

splitWith :: (Word8 -> Bool) -> ByteString -> [ByteString]
splitWith p b
  | B.null b = []
  | otherwise = go b
  where
    go s = case findFrom p s 0 of
      i | i < B.length s -> B.take i s : go (B.drop (i + 1) s)
        | otherwise -> [s]

unfoldr :: (a -> Maybe (Word8, a)) -> a -> ByteString
unfoldr f z = B.pack (Data.List.unfoldr f z)

-- | At most so many bytes, and the seed left when it stopped there.
unfoldrN :: Int -> (a -> Maybe (Word8, a)) -> a -> (ByteString, Maybe a)
unfoldrN n f = go n []
  where
    go i done z
      | i <= 0 = (B.pack (Prelude.reverse done), Just z)
      | otherwise = case f z of
          Nothing -> (B.pack (Prelude.reverse done), Nothing)
          Just (w, z') -> go (i - 1) (w : done) z'

zip :: ByteString -> ByteString -> [(Word8, Word8)]
zip a b = Prelude.zip (B.unpack a) (B.unpack b)

zipWith :: (Word8 -> Word8 -> a) -> ByteString -> ByteString -> [a]
zipWith f a b = Prelude.zipWith f (B.unpack a) (B.unpack b)

packZipWith :: (Word8 -> Word8 -> Word8) -> ByteString -> ByteString -> ByteString
packZipWith f a b = B.pack (zipWith f a b)

unzip :: [(Word8, Word8)] -> (ByteString, ByteString)
unzip ps = (B.pack (Prelude.map fst ps), B.pack (Prelude.map snd ps))

interact :: (ByteString -> ByteString) -> IO ()
interact f = B.hGetContents stdin >>= B.putStr . f

getContents :: IO ByteString
getContents = B.hGetContents stdin

hPut :: Handle -> ByteString -> IO ()
hPut h b = L.hPutStr h (L.fromStrict b)

hPutStr :: Handle -> ByteString -> IO ()
hPutStr = hPut

-- | Writes everything: nothing is left over.
hPutNonBlocking :: Handle -> ByteString -> IO ByteString
hPutNonBlocking h b = hPut h b >> return B.empty

hGetSome :: Handle -> Int -> IO ByteString
hGetSome = B.hGet

hGetNonBlocking :: Handle -> Int -> IO ByteString
hGetNonBlocking = B.hGet

appendFile :: FilePath -> ByteString -> IO ()
appendFile path b = withBinaryFile path AppendMode (\h -> hPut h b)

fromStrict :: ByteString -> L.ByteString
fromStrict = L.fromStrict

toStrict :: L.ByteString -> ByteString
toStrict = L.toStrict

-- | A line of input, without its newline character.
hGetLine :: Handle -> IO ByteString
hGetLine h = do
  start <- B.hGet h 1
  -- At the end of the input, the error System.IO's raises.
  if B.null start then fmap (const B.empty) (System.IO.hGetLine h) else go [] start
  where
    go done b
      | B.null b || B.head b == 10 = return (B.concat (Prelude.reverse done))
      | otherwise = B.hGet h 1 >>= go (b : done)

getLine :: IO ByteString
getLine = hGetLine stdin

packCStringLen :: CStringLen -> IO ByteString
packCStringLen (p, n) = fmap B.pack (peekArray n (castPtr p))

packCString :: CString -> IO ByteString
packCString p = lengthArray0 0 p >>= \n -> packCStringLen (p, n)

-- | A copy of the bytes with a zero after them, for the action's duration.
useAsCStringLen :: ByteString -> (CStringLen -> IO a) -> IO a
useAsCStringLen b act = allocaBytes (n + 1) $ \p -> do
  pokeArray p (B.unpack b)
  pokeElemOff p n 0
  act (castPtr p, n)
  where
    n = B.length b

useAsCString :: ByteString -> (CString -> IO a) -> IO a
useAsCString b act = useAsCStringLen b (act . fst)

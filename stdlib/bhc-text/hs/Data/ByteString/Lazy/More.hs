-- |
-- Module      : Data.ByteString.Lazy.More
-- Description : The functions of Data.ByteString.Lazy the builtin table lacks
-- License     : BSD-3-Clause
--
-- Written over the builtin operations. An import of "Data.ByteString.Lazy"
-- that uses one of these names brings this module in.
module Data.ByteString.Lazy.More
  ( break, span, cons, snoc, elem, foldl, foldl', foldr, index, init, last
  , isSuffixOf, map, reverse, singleton, splitAt, unsnoc, all, any, indexMaybe
  , takeWhile, dropWhile, takeWhileEnd, dropWhileEnd, takeEnd, dropEnd
  , breakEnd, spanEnd, stripPrefix, stripSuffix, concatMap, copy, count
  , partition, find, findIndex, findIndexEnd, findIndices, elemIndex
  , elemIndexEnd, elemIndices, notElem, foldr', foldl1, foldl1', foldr1
  , foldr1', maximum, minimum, group, groupBy, inits, tails, intercalate
  , intersperse, transpose, mapAccumL, mapAccumR, scanl, scanl1, scanr, scanr1
  , replicate, split, splitWith, unfoldr, zip, zipWith, packZipWith, unzip
  , appendFile, (!?), uncons, cons', concat, compareLength, hPut
  , hPutNonBlocking, hGet, hGetNonBlocking, getContents
  , unpack
  ) where

import Prelude hiding
  ( break, span, elem, foldl, foldr, init, last, map, reverse, splitAt, all
  , any, takeWhile, dropWhile, concatMap, notElem, foldl1, foldr1, maximum
  , minimum, scanl, scanl1, scanr, scanr1, replicate, zip, zipWith, unzip
  , appendFile, concat, getContents
  )
import qualified Data.ByteString as B
import Data.ByteString.Lazy (ByteString, fromStrict, toStrict)
import qualified Data.ByteString.Lazy as L
import qualified Data.ByteString.More as M
import Data.Int (Int64)
import Data.Word (Word8)
import qualified Prelude
import System.IO (Handle, stdin)

infixl 9 !?

break :: (Word8 -> Bool) -> ByteString -> (ByteString, ByteString)
break a b = both (B.break a (toStrict b))

span :: (Word8 -> Bool) -> ByteString -> (ByteString, ByteString)
span a b = both (B.span a (toStrict b))

cons :: Word8 -> ByteString -> ByteString
cons a b = fromStrict (B.cons a (toStrict b))

snoc :: ByteString -> Word8 -> ByteString
snoc a b = fromStrict (B.snoc (toStrict a) b)

elem :: Word8 -> ByteString -> Bool
elem a b = B.elem a (toStrict b)

foldl :: (a -> Word8 -> a) -> a -> ByteString -> a
foldl a b c = B.foldl a b (toStrict c)

foldl' :: (a -> Word8 -> a) -> a -> ByteString -> a
foldl' a b c = B.foldl' a b (toStrict c)

foldr :: (Word8 -> a -> a) -> a -> ByteString -> a
foldr a b c = B.foldr a b (toStrict c)

index :: ByteString -> Int64 -> Word8
index a b = B.index (toStrict a) (fromIntegral b)

init :: ByteString -> ByteString
init a = fromStrict (B.init (toStrict a))

last :: ByteString -> Word8
last a = B.last (toStrict a)

isSuffixOf :: ByteString -> ByteString -> Bool
isSuffixOf a b = B.isSuffixOf (toStrict a) (toStrict b)

map :: (Word8 -> Word8) -> ByteString -> ByteString
map a b = fromStrict (B.map a (toStrict b))

reverse :: ByteString -> ByteString
reverse a = fromStrict (B.reverse (toStrict a))

singleton :: Word8 -> ByteString
singleton a = fromStrict (B.singleton a)

splitAt :: Int64 -> ByteString -> (ByteString, ByteString)
splitAt a b = both (B.splitAt (fromIntegral a) (toStrict b))

unsnoc :: ByteString -> Maybe (ByteString, Word8)
unsnoc a = fmap (\(s, w) -> (fromStrict s, w)) (B.unsnoc (toStrict a))

all :: (Word8 -> Bool) -> ByteString -> Bool
all a b = M.all a (toStrict b)

any :: (Word8 -> Bool) -> ByteString -> Bool
any a b = M.any a (toStrict b)

indexMaybe :: ByteString -> Int64 -> Maybe Word8
indexMaybe a b = M.indexMaybe (toStrict a) (fromIntegral b)

takeWhile :: (Word8 -> Bool) -> ByteString -> ByteString
takeWhile a b = fromStrict (M.takeWhile a (toStrict b))

dropWhile :: (Word8 -> Bool) -> ByteString -> ByteString
dropWhile a b = fromStrict (M.dropWhile a (toStrict b))

takeWhileEnd :: (Word8 -> Bool) -> ByteString -> ByteString
takeWhileEnd a b = fromStrict (M.takeWhileEnd a (toStrict b))

dropWhileEnd :: (Word8 -> Bool) -> ByteString -> ByteString
dropWhileEnd a b = fromStrict (M.dropWhileEnd a (toStrict b))

takeEnd :: Int64 -> ByteString -> ByteString
takeEnd a b = fromStrict (M.takeEnd (fromIntegral a) (toStrict b))

dropEnd :: Int64 -> ByteString -> ByteString
dropEnd a b = fromStrict (M.dropEnd (fromIntegral a) (toStrict b))

breakEnd :: (Word8 -> Bool) -> ByteString -> (ByteString, ByteString)
breakEnd a b = both (M.breakEnd a (toStrict b))

spanEnd :: (Word8 -> Bool) -> ByteString -> (ByteString, ByteString)
spanEnd a b = both (M.spanEnd a (toStrict b))

stripPrefix :: ByteString -> ByteString -> Maybe ByteString
stripPrefix a b = fmap fromStrict (M.stripPrefix (toStrict a) (toStrict b))

stripSuffix :: ByteString -> ByteString -> Maybe ByteString
stripSuffix a b = fmap fromStrict (M.stripSuffix (toStrict a) (toStrict b))

concatMap :: (Word8 -> ByteString) -> ByteString -> ByteString
concatMap a b = fromStrict (M.concatMap (toStrict . a) (toStrict b))

copy :: ByteString -> ByteString
copy a = fromStrict (M.copy (toStrict a))

count :: Word8 -> ByteString -> Int64
count a b = fromIntegral (M.count a (toStrict b))

partition :: (Word8 -> Bool) -> ByteString -> (ByteString, ByteString)
partition a b = both (M.partition a (toStrict b))

find :: (Word8 -> Bool) -> ByteString -> Maybe Word8
find a b = M.find a (toStrict b)

findIndex :: (Word8 -> Bool) -> ByteString -> Maybe Int64
findIndex a b = fmap fromIntegral (M.findIndex a (toStrict b))

findIndexEnd :: (Word8 -> Bool) -> ByteString -> Maybe Int64
findIndexEnd a b = fmap fromIntegral (M.findIndexEnd a (toStrict b))

findIndices :: (Word8 -> Bool) -> ByteString -> [Int64]
findIndices a b = Prelude.map fromIntegral (M.findIndices a (toStrict b))

elemIndex :: Word8 -> ByteString -> Maybe Int64
elemIndex a b = fmap fromIntegral (M.elemIndex a (toStrict b))

elemIndexEnd :: Word8 -> ByteString -> Maybe Int64
elemIndexEnd a b = fmap fromIntegral (M.elemIndexEnd a (toStrict b))

elemIndices :: Word8 -> ByteString -> [Int64]
elemIndices a b = Prelude.map fromIntegral (M.elemIndices a (toStrict b))

notElem :: Word8 -> ByteString -> Bool
notElem a b = M.notElem a (toStrict b)

foldr' :: (Word8 -> a -> a) -> a -> ByteString -> a
foldr' a b c = M.foldr' a b (toStrict c)

foldl1 :: (Word8 -> Word8 -> Word8) -> ByteString -> Word8
foldl1 a b = M.foldl1 a (toStrict b)

foldl1' :: (Word8 -> Word8 -> Word8) -> ByteString -> Word8
foldl1' a b = M.foldl1' a (toStrict b)

foldr1 :: (Word8 -> Word8 -> Word8) -> ByteString -> Word8
foldr1 a b = M.foldr1 a (toStrict b)

foldr1' :: (Word8 -> Word8 -> Word8) -> ByteString -> Word8
foldr1' a b = M.foldr1' a (toStrict b)

maximum :: ByteString -> Word8
maximum a = M.maximum (toStrict a)

minimum :: ByteString -> Word8
minimum a = M.minimum (toStrict a)

group :: ByteString -> [ByteString]
group a = Prelude.map fromStrict (M.group (toStrict a))

groupBy :: (Word8 -> Word8 -> Bool) -> ByteString -> [ByteString]
groupBy a b = Prelude.map fromStrict (M.groupBy a (toStrict b))

inits :: ByteString -> [ByteString]
inits a = Prelude.map fromStrict (M.inits (toStrict a))

tails :: ByteString -> [ByteString]
tails a = Prelude.map fromStrict (M.tails (toStrict a))

intercalate :: ByteString -> [ByteString] -> ByteString
intercalate a b = fromStrict (M.intercalate (toStrict a) (Prelude.map toStrict b))

intersperse :: Word8 -> ByteString -> ByteString
intersperse a b = fromStrict (M.intersperse a (toStrict b))

transpose :: [ByteString] -> [ByteString]
transpose a = Prelude.map fromStrict (M.transpose (Prelude.map toStrict a))

mapAccumL :: (acc -> Word8 -> (acc, Word8)) -> acc -> ByteString -> (acc, ByteString)
mapAccumL a b c = fmap fromStrict (M.mapAccumL a b (toStrict c))

mapAccumR :: (acc -> Word8 -> (acc, Word8)) -> acc -> ByteString -> (acc, ByteString)
mapAccumR a b c = fmap fromStrict (M.mapAccumR a b (toStrict c))

scanl :: (Word8 -> Word8 -> Word8) -> Word8 -> ByteString -> ByteString
scanl a b c = fromStrict (M.scanl a b (toStrict c))

scanl1 :: (Word8 -> Word8 -> Word8) -> ByteString -> ByteString
scanl1 a b = fromStrict (M.scanl1 a (toStrict b))

scanr :: (Word8 -> Word8 -> Word8) -> Word8 -> ByteString -> ByteString
scanr a b c = fromStrict (M.scanr a b (toStrict c))

scanr1 :: (Word8 -> Word8 -> Word8) -> ByteString -> ByteString
scanr1 a b = fromStrict (M.scanr1 a (toStrict b))

replicate :: Int64 -> Word8 -> ByteString
replicate a b = fromStrict (M.replicate (fromIntegral a) b)

split :: Word8 -> ByteString -> [ByteString]
split a b = Prelude.map fromStrict (M.split a (toStrict b))

splitWith :: (Word8 -> Bool) -> ByteString -> [ByteString]
splitWith a b = Prelude.map fromStrict (M.splitWith a (toStrict b))

unfoldr :: (a -> Maybe (Word8, a)) -> a -> ByteString
unfoldr a b = fromStrict (M.unfoldr a b)

zip :: ByteString -> ByteString -> [(Word8, Word8)]
zip a b = M.zip (toStrict a) (toStrict b)

zipWith :: (Word8 -> Word8 -> a) -> ByteString -> ByteString -> [a]
zipWith a b c = M.zipWith a (toStrict b) (toStrict c)

packZipWith :: (Word8 -> Word8 -> Word8) -> ByteString -> ByteString -> ByteString
packZipWith a b c = fromStrict (M.packZipWith a (toStrict b) (toStrict c))

unzip :: [(Word8, Word8)] -> (ByteString, ByteString)
unzip a = both (M.unzip a)

appendFile :: FilePath -> ByteString -> IO ()
appendFile a b = M.appendFile a (toStrict b)

(!?) :: ByteString -> Int64 -> Maybe Word8
(!?) = indexMaybe

uncons :: ByteString -> Maybe (Word8, ByteString)
uncons b
  | L.null b = Nothing
  | otherwise = Just (L.head b, L.tail b)

-- | 'cons', strict in the string.
cons' :: Word8 -> ByteString -> ByteString
cons' = cons

concat :: [ByteString] -> ByteString
concat bs = fromStrict (B.concat (Prelude.map toStrict bs))

compareLength :: ByteString -> Int64 -> Ordering
compareLength b n = compare (L.length b) n

hPut :: Handle -> ByteString -> IO ()
hPut = L.hPutStr

-- | Writes everything: nothing is left over.
hPutNonBlocking :: Handle -> ByteString -> IO ByteString
hPutNonBlocking h b = L.hPutStr h b >> return L.empty

hGet :: Handle -> Int -> IO ByteString
hGet h n = fmap fromStrict (B.hGet h n)

hGetNonBlocking :: Handle -> Int -> IO ByteString
hGetNonBlocking = hGet

getContents :: IO ByteString
getContents = L.hGetContents stdin

both :: (B.ByteString, B.ByteString) -> (ByteString, ByteString)
both (a, b) = (fromStrict a, fromStrict b)

unpack :: ByteString -> [Word8]
unpack = Prelude.concatMap B.unpack . L.toChunks

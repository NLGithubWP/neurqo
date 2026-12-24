SELECT COUNT(*) FROM comments as c, postHistory as ph WHERE c.UserId = ph.UserId AND ph.CreationDate>='2013-07-14 05:56:09'::timestamp AND ph.PostHistoryTypeId=2;
